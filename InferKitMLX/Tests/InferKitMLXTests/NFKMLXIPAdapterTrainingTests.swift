//
//  NFKMLXIPAdapterTrainingTests.swift
//  InferKitMLXTests
//
//  IP-Adapter training: the loss and every trained parameter's gradient on the published trainer's own modules
//  (`run_reference.py ip_adapter_loss`, IK_PARITY_IP_ADAPTER_LOSS), the conditions a step leaves out, and train,
//  save, reload round trips through the loader inference uses.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import XCTest
@testable import InferKitMLX

final class NFKMLXIPAdapterTrainingTests: XCTestCase {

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

    private func scratchFile() throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("ip-training-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        directories.append(directory)
        return directory.appendingPathComponent("ip-adapter.safetensors")
    }

    private static let tiny = NFKMLXSDTextToImageConfiguration.tiny
    private static let width = 20

    private func net(over unet: NFKMLXSDUNet? = nil) throws -> NFKMLXIPAdapterNet {
        try NFKMLXIPAdapter.network(over: unet ?? NFKMLXSDUNet(configuration: Self.tiny.unet), adapterURL: nil,
                                    imageEmbeddingDimensions: Self.width, tokenCount: 4)
    }

    private func example(_ seed: UInt64) -> NFKMLXIPAdapterTrainingExample {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: 3)
        let picture = NFKMLXSDTrainingExample(
            mean: MLXRandom.normal([8, 8, 4], key: keys[0]), logVariance: MLXArray.zeros([8, 8, 4]) - 10,
            context: MLXRandom.normal([77, Self.tiny.unet.crossAttentionDimensions], key: keys[1]))
        return NFKMLXIPAdapterTrainingExample(picture: picture, imageEmbedding: MLXRandom.normal([Self.width], key: keys[2]))
    }

    private var emptyCaption: MLXArray { MLXArray.zeros([77, Self.tiny.unet.crossAttentionDimensions]) }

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

    // MARK: - The objective

    /// The arrays of `record` under `prefix`, which their names lose.
    private func part(_ record: [String: MLXArray], _ prefix: String) -> [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: record.compactMap { key, value in
            key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil
        })
    }

    /// The published names of the network's trained parameters.
    private func published(_ net: NFKMLXIPAdapterNet, _ values: [(String, MLXArray)]) throws -> [String: MLXArray] {
        let named = Dictionary(uniqueKeysWithValues: values)
        let paths = Dictionary(uniqueKeysWithValues: net.unet.leafModules().flattened().map { (ObjectIdentifier($0.1), $0.0) })
        var result = [String: MLXArray]()
        for (path, name) in ["image_embeds": "proj", "norm": "norm"] {
            for part in ["weight", "bias"] {
                result["image_proj.\(name).\(part)"] = named["image_proj_model.\(path).\(part)"]
            }
        }
        for (index, attention) in net.unet.crossAttentions.enumerated() {
            for (layer, name) in [(attention.toKIP, "to_k_ip"), (attention.toVIP, "to_v_ip")] {
                let path = try XCTUnwrap(paths[ObjectIdentifier(try XCTUnwrap(layer))])
                result["ip_adapter.\(2 * index + 1).\(name).weight"] = named["unet.\(path).weight"]
            }
        }
        XCTAssertEqual(result.count, values.count, "every trained parameter has a published name")
        return result
    }

    private func recorded() throws -> (net: NFKMLXIPAdapterNet, record: [String: MLXArray]) {
        guard let path = NFKMLXValidationConfig.environment["IK_PARITY_IP_ADAPTER_LOSS"] else {
            throw XCTSkip("set IK_PARITY_IP_ADAPTER_LOSS to the record of run_reference.py ip_adapter_loss")
        }
        let record = try MLX.loadArrays(url: URL(fileURLWithPath: path))
        var configuration = NFKMLXSDUNetConfiguration()
        configuration.blockChannels = [32, 64]
        configuration.attends = [true, false]
        configuration.attentionHeads = [2, 2]
        configuration.onlyCrossAttention = [false, false]
        configuration.transformerLayers = [1, 1]
        configuration.layersPerBlock = 1
        configuration.crossAttentionDimensions = 24
        let unet = NFKMLXSDUNet(configuration: configuration)
        // The attached projections share the UNet's own names' prefix, which the record's frozen weights precede.
        let file = try scratchFile()
        try MLX.save(arrays: part(record, "w::"), url: file)
        try NFKMLXStableDiffusionModels.loadUNetWeights(into: unet, from: file, precision: .float32)
        let net = try net(over: unet)
        let projection = part(record, "a::image_proj.").map { key, value in
            (key.replacingOccurrences(of: "proj.", with: "image_embeds."), value)
        }
        net.imageProjection.update(parameters: ModuleParameters.unflattened(projection))
        return (net, record)
    }

    func testTheObjectiveAndItsGradientsMatchTheReference() throws {
        try requireMLXRuntime()
        let (net, record) = try recorded()
        NFKMLXIPAdapter.freeze(net)
        let started = try published(net, net.trainableParameters().flattened())
        let initial = part(record, "a::")
        XCTAssertEqual(Set(started.keys), Set(initial.keys), "the trained parameters are the trainer's")
        for (name, value) in initial {
            XCTAssertTrue(arrayEqual(try XCTUnwrap(started[name]), value).item(Bool.self), "\(name) starts where the trainer's does")
        }

        func array(_ name: String) throws -> MLXArray { try XCTUnwrap(record[name], name) }
        // The third and fourth captions and the second and fourth references are left out, as the oracle leaves them.
        var context = split(try array("context"), parts: 4), embeddings = split(try array("embeddings"), parts: 4)
        for row in [2, 3] { context[row] = try array("empty").expandedDimensions(axis: 0) }
        for row in [1, 3] { embeddings[row] = MLXArray.zeros(like: embeddings[row]) }
        let arrays = [try array("latents"), concatenated(context), try array("timesteps"), try array("noise"),
                      concatenated(embeddings)]
        let (losses, gradients) = valueAndGrad(model: net) { net, arrays in
            [NFKMLXIPAdapter.loss(net, arrays, objective: .init())]
        }(net, arrays)
        let expected = try array("loss").item(Float.self)
        XCTAssertEqual(losses[0].item(Float.self), expected, accuracy: 2e-5 * max(expected, 1))
        let measured = try published(net, gradients.flattened())
        var floor = 1.0
        for (name, reference) in part(record, "g::") {
            let value = try XCTUnwrap(measured[name], name)
            let agreement = cosine(value, reference)
            floor = min(floor, agreement)
            XCTAssertGreaterThan(agreement, 0.9999, name)
            XCTAssertEqual(largest(value), largest(reference), accuracy: largest(reference) * 0.01 + 1e-9, name)
        }
        print("ip adapter loss: \(losses[0].item(Float.self)) against \(expected), gradient cosine \(floor)")
    }

    func testTheSavedFileIsThePublishedLayout() throws {
        try requireMLXRuntime()
        let (net, record) = try recorded()
        let file = try scratchFile()
        try NFKMLXIPAdapter.save(net, to: file)
        let written = try MLX.loadArrays(url: file), expected = part(record, "a::")
        XCTAssertEqual(Set(written.keys), Set(expected.keys))
        for (name, value) in expected {
            XCTAssertTrue(arrayEqual(try XCTUnwrap(written[name]), value).item(Bool.self), name)
        }
    }

    // MARK: - Batches

    func testOneDrawLeavesOutTheReferenceTheCaptionOrBoth() {
        let rates = NFKMLXIPAdapterDropRates()
        let cases: [(Float, Bool, Bool)] = [(0, true, false), (0.049, true, false), (0.06, false, true), (0.099, false, true),
                                            (0.11, true, true), (0.149, true, true), (0.16, false, false), (0.99, false, false)]
        for (draw, image, caption) in cases {
            let dropped = rates.dropped(at: draw)
            XCTAssertEqual(dropped.image, image, "\(draw)")
            XCTAssertEqual(dropped.caption, caption, "\(draw)")
        }
        let never = NFKMLXIPAdapterDropRates(image: 0, caption: 0, both: 0).dropped(at: 0)
        XCTAssertFalse(never.image || never.caption)
    }

    func testALeftOutConditionIsZeroOrTheEmptyCaption() throws {
        try requireMLXRuntime()
        let batch = (0 ..< 3).map { example($0) }
        let arrays = NFKMLXIPAdapter.arrays(batch, emptyCaption: emptyCaption + 7,
                                            drops: [(true, false), (false, true), (false, false)], objective: .init(),
                                            key: MLXRandom.key(1))
        XCTAssertEqual(arrays[4].shape, [3, Self.width])
        XCTAssertEqual(largest(arrays[4][0]), 0)
        XCTAssertEqual(largest(arrays[4][1] - batch[1].imageEmbedding), 0)
        XCTAssertEqual(largest(arrays[1][0] - batch[0].picture.context), 0)
        XCTAssertEqual(largest(arrays[1][1] - 7), 0)
        XCTAssertEqual(largest(arrays[1][2] - batch[2].picture.context), 0)
    }

    // MARK: - The recipe

    func testANewAdapterStartsFromTheUNetsProjectionsAndFreezesTheRest() throws {
        try requireMLXRuntime()
        let net = try net()
        for attention in net.unet.crossAttentions {
            XCTAssertTrue(arrayEqual(try XCTUnwrap(attention.toKIP).weight, attention.toK.weight).item(Bool.self))
            XCTAssertTrue(arrayEqual(try XCTUnwrap(attention.toVIP).weight, attention.toV.weight).item(Bool.self))
        }
        NFKMLXIPAdapter.freeze(net)
        let trained = net.trainableParameters().flattened().map(\.0)
        XCTAssertEqual(trained.count, 2 * net.unet.crossAttentions.count + 4)
        XCTAssertTrue(trained.allSatisfy { $0.hasPrefix("image_proj_model.") || $0.hasSuffix("_ip.weight") }, "\(trained)")
    }

    func testAHalvedReleaseTrainsTheAdapterAsTheTrainersCopyDoes() throws {
        try requireMLXRuntime()
        func trained(halved: Bool) throws -> (losses: [Float], adapter: [String: [Float]]) {
            let net = try withRandomState(MLXRandom.RandomState(seed: 2)) { try self.net() }
            if halved {
                NFKMLXIPAdapterFineTuning.halveReleased(net)
                let types = Dictionary(uniqueKeysWithValues: net.parameters().flattened().map { ($0.0, $0.1.dtype) })
                let adapter = Set(net.trainableParameters().flattened().map(\.0))
                XCTAssertEqual(Set(types.filter { $0.value == .float32 }.keys), adapter, "the adapter alone stays float32")
            }
            let losses = try NFKMLXIPAdapter.fineTune(net, examples: { _ in [self.example(4)] }, emptyCaption: emptyCaption,
                                                      learningRate: 1e-3, steps: 3, precision: .bfloat16)
            return (losses, Dictionary(uniqueKeysWithValues: net.trainableParameters().flattened()
                .map { ($0.0, $0.1.asArray(Float.self)) }))
        }
        let copied = try trained(halved: false), halved = try trained(halved: true)
        XCTAssertEqual(halved.losses, copied.losses)
        XCTAssertEqual(halved.adapter, copied.adapter)
    }

    func testARunLowersTheLossAndTheAdapterReloadsForInference() throws {
        try requireMLXRuntime()
        let model = NFKMLXSDTextToImageModel(configuration: Self.tiny)
        let unet = NFKMLXSDUNet(configuration: Self.tiny.unet)
        unet.update(parameters: model.pipeline.unet.parameters())
        let net = try net(over: unet)
        let batch = [example(4), example(5)]
        let none = [(image: false, caption: false), (image: false, caption: false)]
        let held = NFKMLXIPAdapter.arrays(batch, emptyCaption: emptyCaption, drops: none, objective: .init(), key: MLXRandom.key(77))
        let before = NFKMLXIPAdapter.loss(net, held, objective: .init()).item(Float.self)
        let query = unet.crossAttentions[0].toK.weight * 1
        eval(query)
        let losses = try NFKMLXIPAdapter.fineTune(net, examples: { _ in batch }, emptyCaption: emptyCaption, learningRate: 5e-3,
                                                  steps: 40, seed: 3)
        XCTAssertEqual(losses.count, 40)
        XCTAssertLessThan(NFKMLXIPAdapter.loss(net, held, objective: .init()).item(Float.self), before)
        XCTAssertTrue(arrayEqual(unet.crossAttentions[0].toK.weight, query).item(Bool.self), "the UNet stays")
        XCTAssertFalse(unet.recomputesBlocksInBackward)

        let file = try scratchFile()
        try NFKMLXIPAdapter.save(net, to: file)
        let latent = MLXRandom.normal([1, 8, 8, 4], key: MLXRandom.key(1)), step = MLXArray([Int32(300)])
        let context = MLXRandom.normal([1, 77, Self.tiny.unet.crossAttentionDimensions], key: MLXRandom.key(2))
        let embedding = MLXRandom.normal([1, Self.width], key: MLXRandom.key(3))
        // The file states its own embedding width and token count.
        let loaded = try NFKMLXIPAdapter.load(from: file, into: model.pipeline.unet)
        XCTAssertEqual(loaded.imageProjection.numTokens, 4)
        let trained = unet(latent, timestep: step, context: context,
                           imageConditioning: net.adapter.conditioning(imageEmbedding: embedding, scale: 1))
        let reloaded = model.pipeline.unet(latent, timestep: step, context: context,
                                           imageConditioning: loaded.conditioning(imageEmbedding: embedding, scale: 1))
        XCTAssertLessThan(largest(reloaded - trained), 1e-4, "the reloaded adapter runs as it trained")
        XCTAssertGreaterThan(largest(trained - model.pipeline.unet(latent, timestep: step, context: context)), 1e-3)
    }

    func testAResumedRunContinuesItsDraws() throws {
        try requireMLXRuntime()
        let batch = [example(4), example(5)], empty = emptyCaption, weights = try net().parameters()
        eval(weights)
        let rates = NFKMLXIPAdapterDropRates(image: 0.3, caption: 0.3, both: 0.1)
        try assertAResumedRunContinuesTheDraws("ip-adapter") { () -> NFKMLXIPAdapterNet in
            let net = try net()
            net.update(parameters: weights)
            return net
        } train: { net, checkpoint, observer in
            try NFKMLXIPAdapter.fineTune(net, examples: { _ in batch }, emptyCaption: empty, dropRates: rates, steps: 4, seed: 5,
                                         checkpoint: checkpoint, observer: observer)
        }
    }

    func testARunContinuesFromAnAdapterFileInFloat32() throws {
        try requireMLXRuntime()
        let first = try net()
        let file = try scratchFile()
        try NFKMLXIPAdapter.save(first, to: file)
        let halves = try MLX.loadArrays(url: file).mapValues { $0.asType(.float16) }
        let published = try scratchFile()
        try MLX.save(arrays: halves, url: published)
        let next = try NFKMLXIPAdapter.network(over: NFKMLXSDUNet(configuration: Self.tiny.unet), adapterURL: published,
                                               imageEmbeddingDimensions: Self.width, tokenCount: 4)
        NFKMLXIPAdapter.freeze(next)
        for (name, value) in next.trainableParameters().flattened() {
            XCTAssertEqual(value.dtype, .float32, name)
        }
        XCTAssertEqual(largest(next.imageProjection.imageEmbeds.weight
                               - (try XCTUnwrap(halves["image_proj.proj.weight"])).asType(.float32)), 0)
        XCTAssertThrowsError(try NFKMLXIPAdapter.network(over: NFKMLXSDUNet(configuration: Self.tiny.unet), adapterURL: published,
                                                         imageEmbeddingDimensions: Self.width + 1, tokenCount: 4),
                             "an adapter of another width")
    }

    func testABadBatchEndsTheRunWithItsReason() throws {
        try requireMLXRuntime()
        let net = try net(), good = example(1)
        var narrow = good
        narrow.imageEmbedding = MLXArray.zeros([Self.width - 1])
        XCTAssertThrowsError(try NFKMLXIPAdapter.fineTune(net, examples: { _ in [] }, emptyCaption: emptyCaption, steps: 1))
        XCTAssertThrowsError(try NFKMLXIPAdapter.fineTune(net, examples: { _ in [good] }, emptyCaption: MLXArray.zeros([3, 2]),
                                                          steps: 1))
        var steps = 0
        XCTAssertThrowsError(try NFKMLXIPAdapter.fineTune(net, examples: { $0 < 2 ? [good] : [narrow] }, emptyCaption: emptyCaption,
                                                          steps: 6, observer: { _ in steps += 1; return true })) { error in
            XCTAssertTrue("\(error)".contains("embedding"), "\(error)")
        }
        XCTAssertEqual(steps, 2, "a bad batch trains nothing")
    }

    // MARK: - The release

    // Thirty-two updates of the published adapter over Stable Diffusion 1.5 at a quarter of its trained area, then the file
    // it writes behind the text-to-image backend.
    func testTheReleasedAdapterTrainsOverStableDiffusion15() throws {
        try requireMLXRuntime()
        let environment = NFKMLXValidationConfig.environment
        guard let release = environment["IK_VAL_SD15_DIR"], let adapter = environment["IK_VAL_IPADAPTER"] else {
            throw XCTSkip("set IK_VAL_SD15_DIR and IK_VAL_IPADAPTER")
        }
        let directory = URL(fileURLWithPath: release)
        let space = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let canvas = try XCTUnwrap(CGContext(data: nil, width: 256, height: 256, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                             bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        canvas.setFillColor(CGColor(red: 0.9, green: 0.4, blue: 0.1, alpha: 1))
        canvas.fill(CGRect(x: 32, y: 32, width: 128, height: 160))
        let picture = try XCTUnwrap(canvas.makeImage())
        let embedding = MLXRandom.normal([1024], key: MLXRandom.key(12))
        var examples = [NFKMLXIPAdapterTrainingExample](), empty = MLXArray(0)
        do {
            let reader = try NFKMLXSDExampleReader(directoryURL: directory, resolution: 256)
            examples = [NFKMLXIPAdapterTrainingExample(picture: try reader.example(image: picture, caption: "a square"),
                                                       imageEmbedding: embedding)]
            empty = reader.captionStates("")
            eval(empty)
        }
        NFKMLXGPU.clearCache()
        let file = try scratchFile()
        try autoreleasepool {
            let net = try NFKMLXIPAdapter.network(directoryURL: directory, adapterURL: URL(fileURLWithPath: adapter))
            // Four draws, since one timestep's loss says little about the others.
            let held = NFKMLXIPAdapter.arrays(Array(repeating: examples[0], count: 4), emptyCaption: empty,
                                              drops: Array(repeating: (image: false, caption: false), count: 4),
                                              objective: .init(), key: MLXRandom.key(70))
            let before = NFKMLXIPAdapter.loss(net, held, objective: .init()).item(Float.self)
            let losses = try NFKMLXIPAdapter.fineTune(net, examples: { _ in examples }, emptyCaption: empty, steps: 32)
            let after = NFKMLXIPAdapter.loss(net, held, objective: .init()).item(Float.self)
            print("ip adapter release: held-out loss \(before) → \(after), last step \(losses.last ?? 0)")
            XCTAssertLessThan(after, 0.9 * before)
            try NFKMLXIPAdapter.save(net, to: file)
        }
        NFKMLXGPU.clearCache()
        let backend = try NFKMLXTextToImage.imageAdapterBackend(model: .stableDiffusion15, directoryURL: directory, adapterURL: file,
                                                                scale: 0.7)
        let values = embedding.asArray(Float.self).map { NSNumber(value: $0) }
        let result = try backend.runInference(for: NFKInferenceRequest(
            inputs: [NFKInputPrompt: "a square", NFKMLXInputImageEmbedding: values],
            parameters: [NFKParameterSteps: 2, NFKParameterWidth: 256, NFKParameterHeight: 256]))
        XCTAssertNotNil(result.output(forKey: NFKOutputImage))
    }

    /// The Objective-C entry over the release, in float32 and with the UNet held in bfloat16.
    func testTheEntryHoldsTheReleaseInLessMemoryAtHalfPrecision() throws {
        try requireMLXRuntime()
        guard let release = NFKMLXValidationConfig.environment["IK_VAL_SD15_DIR"] else {
            throw XCTSkip("set IK_VAL_SD15_DIR to the stable-diffusion-v1-5 directory")
        }
        let picture = try NFKMLXImageBridge.cgImage(from: MLXArray.ones([256, 256, 3]) * 0.4, options: NFKMLXImageOptions())
        let embedding = MLXRandom.normal([1024], key: MLXRandom.key(12)).asArray(Float.self).map { NSNumber(value: $0) }
        var peaks = [Int]()
        for half in [false, true] {
            let options = NFKMLXIPAdapterFineTuneOptions(), file = try scratchFile()
            (options.steps, options.batchSize, options.resolution, options.trainsInHalfPrecision) = (3, 1, 256, half)
            NFKMLXGPU.clearCache()
            NFKMLXGPU.resetPeakMemory()
            let losses = try autoreleasepool {
                try NFKMLXIPAdapterFineTuning.fineTune(
                    model: .stableDiffusion15, directoryURL: URL(fileURLWithPath: release), adapterURL: nil, images: [picture],
                    captions: ["a gray square"], imageEmbeddings: [embedding], options: options, outputURL: file)
            }
            peaks.append(NFKMLXGPU.peakMemory)
            XCTAssertEqual(losses.count, 3)
            XCTAssertTrue(losses.allSatisfy { $0.floatValue.isFinite })
            XCTAssertTrue(try MLX.loadArrays(url: file).values.allSatisfy { $0.dtype == .float32 })
        }
        print("ip adapter entry: peak \(peaks[0] >> 20) MB in float32, \(peaks[1] >> 20) MB in bfloat16")
        XCTAssertLessThan(peaks[1], peaks[0])
    }
}
