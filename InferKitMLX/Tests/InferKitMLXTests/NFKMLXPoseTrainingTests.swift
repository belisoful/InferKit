//
//  NFKMLXPoseTrainingTests.swift
//  InferKitMLXTests
//
//  ViTPose's and SimpleBaseline's fine-tunes: the loss, the gradients, the running statistics, the layers' rates, and the
//  loaders' heatmaps on the references' own code (`run_reference.py pose_loss`, IK_PARITY_POSE_LOSS), the augmentation's
//  geometry, and train, save, reload round trips through the backends.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXPoseTrainingTests: XCTestCase {

    private var directories = [URL]()

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUp() {
        super.setUp()
        guard NFKMLXGPU.metalLibraryURL != nil else { return }
        NFKMLXRandom.seed(20_261_227)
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
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("pose-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory
    }

    /// A black picture with a white disc.
    private func disc(width: Int, height: Int, x: Int, y: Int, radius: Int) throws -> CGImage {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for row in 0 ..< height {
            for column in 0 ..< width {
                let (dx, dy) = (column - x, row - y)
                let level: UInt8 = dx * dx + dy * dy <= radius * radius ? 255 : 0
                for channel in 0 ..< 3 {
                    bytes[(row * width + column) * 4 + channel] = level
                }
                bytes[(row * width + column) * 4 + 3] = 255
            }
        }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: width * 4,
                                     space: CGColorSpaceCreateDeviceRGB(),
                                     bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    private func joint(_ index: Int, _ x: Double, _ y: Double, confidence: Double = 1) -> NFKKeypoint {
        NFKKeypoint(name: nil, index: index, position: CGPoint(x: x, y: y), confidence: confidence)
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

    private func record() throws -> [String: MLXArray] {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_POSE_LOSS"] else {
            throw XCTSkip("set IK_PARITY_POSE_LOSS to the record of run_reference.py pose_loss")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func release(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key] else {
            throw XCTSkip("set \(key) to a ViTPose release directory")
        }
        return URL(fileURLWithPath: path)
    }

    // MARK: - The training step

    /// The recorded arrays under `prefix`, by this package's names and in its layout.
    private func part(_ record: [String: MLXArray], _ prefix: String, name: (String) -> String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            guard key.hasPrefix(prefix) else { return nil }
            let key = String(key.dropFirst(prefix.count))
            guard value.ndim == 4 else { return (name(key), value) }
            return (name(key), key.contains("deconv") ? value.transposed(1, 2, 3, 0) : value.transposed(0, 2, 3, 1))
        })
    }

    /// SimpleBaseline's own checkpoint has no `backbone.` prefix.
    private func simpleName(_ key: String) -> String {
        let head = key.hasPrefix("deconv_layers.") || key.hasPrefix("final_layer.")
        return NFKMLXPose.remapReferenceKey(head ? key : "backbone." + key)
    }

    /// A softmax takes away what a key's bias adds to every score, so that bias has no gradient: both sides hold rounding there,
    /// and the farthest the reference's own rounding goes when its sums run in other orders is the bound on ours.
    private func isIdle(_ key: String) -> Bool {
        key.hasSuffix("attention.key.bias")
    }

    private func compare(_ net: some NFKPoseNetwork, _ record: [String: MLXArray], prefix: String, scale: Float,
                         name: (String) -> String) throws {
        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[prefix + name], prefix + name) }
        let objective = NFKMLXHeatmapObjective(scale: scale)
        net.unfreeze()
        NFKMLXTrainer.freezeHeldState(of: net)
        NFKMLXTrainer.enterTrainingMode(net)
        defer { net.train(false) }
        let (losses, gradients) = valueAndGrad(model: net) { net, arrays in
            [objective.loss(heatmaps: net.heatmaps(arrays[0]), target: arrays[1], weights: arrays[2])]
        }(net, [try array("pixels"), try array("target"), try array("weights")])
        let expected = try array("loss").item(Float.self)
        XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 1e-4 * expected, prefix)

        let flat = Dictionary(uniqueKeysWithValues: gradients.flattened())
        let norms = part(record, prefix + "n::", name: name), idle = part(record, prefix + "idle::", name: name)
        XCTAssertEqual(Set(flat.keys), Set(norms.keys), "every parameter trains, and no running statistic")
        let widest = part(record, prefix + "g::", name: name).values.map { largest($0) }.max() ?? 0
        for (key, norm) in norms {
            let value = try XCTUnwrap(flat[key], key), expected = norm.item(Float.self)
            let own = sqrt(value.square().sum()).item(Float.self)
            guard !isIdle(key) else {
                let farthest = try largest(XCTUnwrap(idle[key], key))
                XCTAssertLessThan(farthest, 1e-5 * widest, prefix + key)
                XCTAssertLessThanOrEqual(own, farthest, prefix + key)
                print("pose-loss idle \(prefix)\(key) \(own) against \(expected), \(own / farthest) of the farthest order")
                continue
            }
            XCTAssertEqual(own, expected, accuracy: 0.01 * expected, prefix + key)
        }
        var floor = 1.0
        for (key, reference) in part(record, prefix + "g::", name: name) where !isIdle(key) {
            let agreement = cosine(try XCTUnwrap(flat[key], key), reference)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, prefix + key)
        }
        let stored = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        for (key, reference) in part(record, prefix + "s::", name: name) {
            let difference = largest(try XCTUnwrap(stored[key], key) - reference)
            XCTAssertLessThan(difference, 1e-3 * max(largest(reference), 1e-3), prefix + key)
        }
        print("VALIDATION PARITY pose-loss \(prefix) \(losses[0].item(Float.self)) against \(expected), gradient cosine floor \(floor)")
    }

    func testViTPosesTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        for (prefix, key) in [("vit.", "IK_VAL_VITPOSE"), ("classic.", "IK_VAL_VITPOSE_BASE")] {
            let net = try NFKMLXVitPose.network(directoryURL: try release(key))
            try compare(net, record, prefix: prefix, scale: 1) { $0 }
        }
    }

    func testSimpleBaselinesTrainingStepMatchesTheReference() throws {
        try requireMLXRuntime()
        let record = try record()
        let configuration = NFKMLXPoseConfiguration(backbone: NFKMLXResNetConfiguration(blocks: [1, 1, 1, 1]), inputHeight: 128,
                                                    inputWidth: 96, deconvChannels: 16, keypointCount: 5)
        let net = NFKMLXPose.makeNet(configuration)
        try NFKMLXWeights.apply(part(record, "simple.w::", name: simpleName).map { ($0.key, $0.value) }, to: net)
        try compare(net, record, prefix: "simple.", scale: 0.5, name: simpleName)
    }

    func testEachLayerLearnsAtTheReferencesRate() throws {
        try requireMLXRuntime()
        let record = try record(), prefix = "vit.group::"
        let net = NFKMLXVitPose.makeNet()
        var checked = 0
        for (key, value) in net.trainableParameters().flattened() {
            let expected = try XCTUnwrap(record[prefix + key], key).asArray(Float.self)
            let group = NFKMLXVitPose.parameterGroup(key, dimensions: value.ndim, layers: 12, rateDecay: 0.75)
            XCTAssertEqual(group.rateScale, expected[0], accuracy: 1e-6, key)
            XCTAssertEqual(group.weightDecay, expected[1], accuracy: 1e-7, key)
            checked += 1
        }
        XCTAssertEqual(checked, record.keys.filter { $0.hasPrefix(prefix) }.count)
    }

    func testTheLoadersPlaceJointsAsTheReferencesDo() throws {
        try requireMLXRuntime()
        let record = try record()
        func values(_ name: String) throws -> [Float] { try XCTUnwrap(record[name], name).asArray(Float.self) }
        let joints = try values("joints"), visible = try values("visible")
        let geometry = NFKMLXVitPoseConfiguration.baseSimple.geometry
        XCTAssertEqual(geometry, NFKMLXPoseConfiguration.simpleBaseline.geometry)
        for (kind, style) in [("udp.", NFKPoseStyle.vitPose), ("affine.", .simpleBaseline)] {
            let regions = try values(kind + "region"), matrices = try values(kind + "matrix"), moved = try values(kind + "moved")
            let maps = try XCTUnwrap(record[kind + "maps"]), weights = try XCTUnwrap(record[kind + "weights"])
            for crop in 0 ..< 4 {
                let region = regions[crop * 5 ..< crop * 5 + 5].map(Double.init)
                let transform = style.transform(NFKPoseRegion(centerX: region[0], centerY: region[1], width: region[2],
                                                              height: region[3], rotation: region[4]), to: geometry)
                let row = [transform.a, transform.b, transform.c, transform.d, transform.e, transform.f]
                for (index, value) in row.enumerated() {
                    XCTAssertEqual(value, Double(matrices[crop * 6 + index]), accuracy: 1e-3, "\(kind) crop \(crop) entry \(index)")
                }
                var placed = [NFKPoseJoint]()
                for joint in 0 ..< 17 {
                    let index = crop * 17 + joint
                    let point = transform.apply(Double(joints[index * 2]), Double(joints[index * 2 + 1]))
                    XCTAssertEqual(point.x, Double(moved[index * 2]), accuracy: 2e-3)
                    XCTAssertEqual(point.y, Double(moved[index * 2 + 1]), accuracy: 2e-3)
                    placed.append(NFKPoseJoint(x: point.x, y: point.y, visible: visible[index] > 0))
                }
                let target = style.target(placed, geometry: geometry)
                XCTAssertEqual(target.weights.asArray(Float.self), weights[crop].asArray(Float.self), "\(kind) crop \(crop)")
                XCTAssertLessThan(largest(target.heatmaps - maps[crop]), 2e-3, "\(kind) crop \(crop)")
            }
        }
    }

    // MARK: - Reading a picture

    func testTheScheduleWarmsUpAndStepsDown() {
        let long = NFKMLXVitPose.referenceSchedule(steps: 21_000)
        XCTAssertEqual(long.multiplier(0), 0.001, accuracy: 1e-6)
        XCTAssertEqual(long.multiplier(250), 1 - 0.5 * 0.999, accuracy: 1e-6)
        XCTAssertEqual(long.multiplier(500), 1)
        XCTAssertEqual(long.multiplier(16_999), 1)
        XCTAssertEqual(long.multiplier(17_000), 0.1)
        XCTAssertEqual(long.multiplier(20_000), 0.01)
        XCTAssertEqual(NFKMLXVitPose.referenceSchedule(steps: 100).multiplier(10), 1)
        XCTAssertEqual(NFKMLXVitPose.referenceSchedule(steps: 1).multiplier(0), 0.01)
    }

    func testAWholePicturesLabelsComeBackFromTheirHeatmaps() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXVitPoseConfiguration.baseSimple
        configuration.keypointCount = 3
        let picture = NFKMLXPoseTrainingPicture(image: try disc(width: 300, height: 200, x: 90, y: 120, radius: 10),
                                                pose: [joint(0, 0.3, 0.6), joint(2, 0.71, 0.24), joint(1, 0.5, 0.5, confidence: 0)])
        let example = try NFKMLXVitPose.trainingExample(picture, configuration: configuration)
        XCTAssertEqual(example.image.shape, [256, 192, 3])
        XCTAssertEqual(example.heatmaps.shape, [64, 48, 3])
        XCTAssertEqual(example.weights.asArray(Float.self), [1, 0, 1])
        XCTAssertEqual(largest(example.heatmaps[0..., 0..., 1]), 0)
        let found = NFKVitPoseDecoding.keypoints(from: example.heatmaps.expandedDimensions(axis: 0), jointNames: nil)
        for label in [picture.pose[0], picture.pose[1]] {
            XCTAssertEqual(found[label.index].position.x, label.position.x, accuracy: 0.003)
            XCTAssertEqual(found[label.index].position.y, label.position.y, accuracy: 0.003)
        }
    }

    /// The brightest region's center, in the crop's pixels.
    private func center(_ image: MLXArray) -> (x: Double, y: Double, mass: Double) {
        let levels = (image[0..., 0..., 0] * 0.229 + 0.485).asArray(Float.self)
        let width = image.dim(1)
        var x = 0.0, y = 0.0, mass = 0.0
        for (index, level) in levels.enumerated() where level > 0.1 {
            x += Double(level) * Double(index % width)
            y += Double(level) * Double(index / width)
            mass += Double(level)
        }
        return mass > 0 ? (x / mass, y / mass, mass) : (0, 0, 0)
    }

    func testTheAugmentationMovesTheJointWithThePicture() throws {
        try requireMLXRuntime()
        let image = try disc(width: 400, height: 300, x: 250, y: 120, radius: 9)
        let box = NFKDetection(label: "person", classIndex: 0, confidence: 1,
                               boundingBox: CGRect(x: 0.4, y: 0.15, width: 0.4, height: 0.7))
        let picture = NFKMLXPoseTrainingPicture(image: image, pose: [joint(0, 250.0 / 400, 120.0 / 300)], person: box)
        let skeleton = NFKMLXPoseSkeleton(flipPairs: [])
        var geometry = NFKMLXVitPoseConfiguration.baseSimple.geometry
        geometry.joints = 1
        for (style, slack) in [(NFKPoseStyle.vitPose, 0.0), (.simpleBaseline, 2.0)] {
            var checked = 0
            // Unbiased processing spans the crop from its first pixel to its last, so a cell is a little over 4 pixels.
            let across = style.unbiased ? 191.0 / 47 : 4, down = style.unbiased ? 255.0 / 63 : 4
            for seed in UInt64(0) ..< 24 {
                let example = try NFKPoseRecipe.example(picture, geometry: geometry, style: style, skeleton: skeleton, seed: seed,
                                                        normalized: NFKMLXVitPoseNet.normalized)
                let maps = example.heatmaps.reshaped([-1]).asArray(Float.self)
                let peak = try XCTUnwrap(maps.indices.max { maps[$0] < maps[$1] })
                let (column, row) = (peak % 48, peak / 48)
                // A disc cut by the crop's edge has its center elsewhere.
                guard example.weights.item(Float.self) == 1, (6 ..< 42).contains(column), (6 ..< 58).contains(row) else { continue }
                let found = center(example.image)
                XCTAssertGreaterThan(found.mass, 0, "seed \(seed)")
                XCTAssertEqual(found.x, Double(column) * across, accuracy: 3.2 + slack, "seed \(seed)")
                XCTAssertEqual(found.y, Double(row) * down, accuracy: 3.2 + slack, "seed \(seed)")
                checked += 1
            }
            XCTAssertGreaterThan(checked, 8, "most of the crops keep the joint")
        }
    }

    func testAMirroredPersonSwapsTheirSides() throws {
        let joints = [NFKPoseJoint(x: 10, y: 1, visible: true), NFKPoseJoint(x: 20, y: 2, visible: true),
                      NFKPoseJoint(x: 30, y: 3, visible: false)]
        let mirrored = try NFKPoseRecipe.mirroredJoints(joints, skeleton: NFKMLXPoseSkeleton(flipPairs: [[1, 2]]), width: 100)
        XCTAssertEqual(mirrored.map(\.x), [89, 69, 79])
        XCTAssertEqual(mirrored.map(\.y), [1, 3, 2])
        XCTAssertEqual(mirrored.map(\.visible), [true, false, true])
        XCTAssertEqual(NFKMLXPoseSkeleton.coco.flipPairs.count, 8)
        XCTAssertEqual(NFKMLXPoseSkeleton.coco.flipPairs.last, [15, 16])
        XCTAssertThrowsError(try NFKPoseRecipe.mirroredJoints(joints, skeleton: .coco, width: 100))
    }

    func testHalfABodyKeepsOneHalf() throws {
        let geometry = NFKMLXVitPoseConfiguration.baseSimple.geometry
        // The upper joints lie above 100 and the lower ones below 300.
        let joints = (0 ..< 17).map { (index: Int) -> NFKPoseJoint in
            let row: Int = index < 11 ? index * 9 : 300 + index
            return NFKPoseJoint(x: Double(index * 7), y: Double(row), visible: true)
        }
        var generator = NFKMLXSplitMix64(seed: 5)
        var upper = 0
        for _ in 0 ..< 200 {
            let region = try XCTUnwrap(NFKPoseRecipe.halfBody(joints, skeleton: .coco, geometry: geometry, generator: &generator))
            XCTAssertEqual(region.width / region.height, 0.75, accuracy: 1e-9)
            upper += region.centerY < 100 ? 1 : 0
        }
        XCTAssertEqual(Double(upper) / 200, 0.69, accuracy: 0.12)
    }

    func testUnusablePicturesAreRefused() throws {
        try requireMLXRuntime()
        let image = try disc(width: 40, height: 40, x: 20, y: 20, radius: 5)
        func example(_ pose: [NFKKeypoint], box: CGRect? = nil) throws -> NFKMLXPoseTrainingExample {
            let person = box.map { NFKDetection(label: nil, classIndex: 0, confidence: 1, boundingBox: $0) }
            return try NFKMLXVitPose.trainingExample(NFKMLXPoseTrainingPicture(image: image, pose: pose, person: person))
        }
        XCTAssertThrowsError(try example([]), "no joint")
        XCTAssertThrowsError(try example([joint(17, 0.5, 0.5)]), "a joint the network lacks")
        XCTAssertThrowsError(try example([joint(0, 0.5, 0.5)], box: .zero), "an empty box")
        let good = try example([joint(0, 0.5, 0.5)])
        let net = NFKMLXVitPose.makeNet(.tiny)
        XCTAssertThrowsError(try NFKMLXVitPose.fineTune(net, examples: { _ in [good] }, steps: 1), "another network's sizes")
        XCTAssertThrowsError(try NFKMLXVitPose.fineTune(net, examples: { _ in [] }, steps: 1), "an empty batch")
    }

    // MARK: - Training

    func testStochasticDepthActsOnlyInTraining() throws {
        try requireMLXRuntime()
        let net = NFKMLXVitPose.makeNet(.tiny)
        let image = MLXRandom.normal([2, 64, 48, 3])
        let plain = net.heatmaps(image)
        eval(plain)
        net.backbone.dropPath.rate = 0.9
        XCTAssertEqual(largest(net.heatmaps(image) - plain), 0)
        net.train(true)
        XCTAssertTrue((0 ..< 8).contains { _ in largest(net.heatmaps(image) - plain) > 1e-6 })
    }

    private func labeled() throws -> NFKMLXPoseTrainingPicture {
        NFKMLXPoseTrainingPicture(image: try disc(width: 120, height: 160, x: 60, y: 80, radius: 30),
                                  pose: [joint(0, 0.25, 0.5), joint(1, 0.75, 0.5), joint(2, 0.5, 0.3), joint(3, 0.5, 0.7)])
    }

    func testATinyViTPoseTrainsAndReloadsThroughItsDirectory() throws {
        try requireMLXRuntime()
        let directory = try scratchDirectory(), configuration = NFKMLXVitPoseConfiguration.tiny
        let release: [String: Any] = [
            "model_type": "vitpose", "use_simple_decoder": true, "scale_factor": 4,
            "id2label": Dictionary(uniqueKeysWithValues: (0 ..< 17).map { ("\($0)", "joint") }),
            "backbone_config": ["hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "mlp_ratio": 4,
                                "image_size": [64, 48], "patch_size": [16, 16], "layer_norm_eps": 1e-12]]
        try JSONSerialization.data(withJSONObject: release).write(to: directory.appendingPathComponent("config.json"))

        let net = NFKMLXVitPose.makeNet(configuration)
        let example = try NFKMLXVitPose.trainingExample(try labeled(), configuration: configuration)
        let losses = try NFKMLXVitPose.fineTune(net, examples: { _ in [example, example] }, learningRate: 5e-3, dropPath: 0.1,
                                                steps: 60, seed: 3)
        XCTAssertEqual(losses.count, 60)
        XCTAssertLessThan(try XCTUnwrap(losses.last), 0.8 * losses[0])
        XCTAssertEqual(net.backbone.dropPath.rate, 0, "a trained network runs whole")
        net.train(false)
        try NFKMLXWeights.save(net, to: directory.appendingPathComponent("model.safetensors"))

        // The config names 17 joints and the weights hold 4: the weights decide.
        let reloaded = try NFKMLXVitPose.network(directoryURL: directory)
        XCTAssertEqual(reloaded.configuration.keypointCount, 4)
        let batch = example.image.expandedDimensions(axis: 0)
        XCTAssertLessThan(largest(reloaded.heatmaps(batch) - net.heatmaps(batch)), 1e-5)
        let backend = try NFKMLXVitPose.backend(directoryURL: directory, jointNames: ["left", "right", "top", "bottom"])
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: try labeled().image]))
        let pose = try XCTUnwrap(result.output(forKey: NFKOutputPose) as? [NFKKeypoint])
        XCTAssertEqual(pose.compactMap(\.name), ["left", "right", "top", "bottom"])
    }

    func testATinySimpleBaselineTrainsAndReloads() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXPoseConfiguration.tiny
        let net = NFKMLXPose.makeNet(configuration)
        let example = try NFKMLXPose.trainingExample(try labeled(), configuration: configuration)
        let losses = try NFKMLXPose.fineTune(net, examples: { _ in [example, example] }, steps: 40)
        XCTAssertLessThan(try XCTUnwrap(losses.last), 0.8 * losses[0])
        net.train(false)
        let file = try scratchDirectory().appendingPathComponent("tuned.safetensors")
        try NFKMLXWeights.save(net, to: file)

        var other = configuration
        other.keypointCount = 9
        let reloaded = try NFKMLXPose.network(weightsURL: file, configuration: other)
        XCTAssertEqual(reloaded.configuration.keypointCount, 4, "the weights say how many joints they find")
        let batch = example.image.expandedDimensions(axis: 0)
        XCTAssertLessThan(largest(reloaded.heatmaps(batch) - net.heatmaps(batch)), 1e-5)

        let retargeted = try NFKMLXPose.network(weightsURL: file, keypointCount: 6, configuration: configuration)
        XCTAssertEqual(retargeted.heatmaps(batch).dim(3), 6)
        XCTAssertEqual(largest(retargeted.deconv[0].weight - net.deconv[0].weight), 0, "only the last convolution starts over")
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let configuration = NFKMLXPoseConfiguration.tiny
        let net = NFKMLXPose.makeNet(configuration)
        let example = try NFKMLXPose.trainingExample(try labeled(), configuration: configuration)
        XCTAssertThrowsError(try NFKMLXPose.fineTune(net, examples: { _ in [] }, steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXPose.fineTune(net, examples: { $0 < 2 ? [example, example] : [] }, steps: 4,
                                                     observer: { _ in steps += 1; return true }))
        XCTAssertEqual(steps, 2, "a bad batch trains nothing")
    }

    func testTheHeadTrainsOverAFrozenBackbone() throws {
        try requireMLXRuntime()
        var configuration = NFKMLXVitPoseConfiguration.tiny
        configuration.decoder = .classic
        let net = NFKMLXVitPose.makeNet(configuration)
        let before = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1 + 0) })
        eval(Array(before.values))
        let example = try NFKMLXVitPose.trainingExample(try labeled(), configuration: configuration)
        try NFKMLXVitPose.fineTune(net, examples: { _ in [example, example] }, trainable: .head, steps: 3)
        for (key, value) in net.parameters().flattened() {
            let moved = largest(value - (try XCTUnwrap(before[key])))
            if key.hasPrefix("backbone.") {
                XCTAssertEqual(moved, 0, key)
            } else {
                XCTAssertGreaterThan(moved, 0, key)
            }
        }
    }

    func testAReleasedNetworkLearnsJointsOfItsOwn() throws {
        try requireMLXRuntime()
        let weights = try release("IK_VAL_VITPOSE").appendingPathComponent("model.safetensors")
        let image = try disc(width: 240, height: 320, x: 150, y: 110, radius: 40)
        let picture = NFKMLXPoseTrainingPicture(image: image, pose: [joint(0, 110.0 / 240, 110.0 / 320), joint(1, 190.0 / 240, 110.0 / 320)])
        let options = NFKMLXPoseFineTuneOptions()
        options.keypointCount = 2
        options.trainable = .head
        options.learningRate = 1e-3
        options.batchSize = 1
        options.augments = false
        options.steps = 150
        let tuned = try scratchDirectory().appendingPathComponent("tuned.safetensors")
        let losses = try NFKMLXVitPose.fineTune(variant: .baseSimple, weightsURL: weights, pictures: [picture], options: options,
                                                outputURL: tuned)
        XCTAssertLessThan(try XCTUnwrap(losses.last).floatValue, 0.2 * losses[0].floatValue)

        let backend = try NFKMLXVitPose.backend(weightsURL: tuned, jointNames: ["left", "right"])
        let result = try backend.runInference(for: NFKInferenceRequest(inputs: [NFKInputImage: image]))
        let pose = try XCTUnwrap(result.output(forKey: NFKOutputPose) as? [NFKKeypoint])
        XCTAssertEqual(pose.count, 2)
        for (found, label) in zip(pose, picture.pose) {
            XCTAssertEqual(found.position.x, label.position.x, accuracy: 0.03)
            XCTAssertEqual(found.position.y, label.position.y, accuracy: 0.03)
        }
    }
}
