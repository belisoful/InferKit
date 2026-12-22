//
//  NFKMLXTripoSGTests.swift
//  InferKitMLXTests
//
//  The structural tests run tiny configurations with random weights; each mechanism test also computes a
//  plausible wrong mechanism and asserts the port separates from it. The parity tests read the releases
//  (IK_VAL_TRIPOSG, IK_VAL_TRIPOSG_SCRIBBLE), the oracle records (IK_PARITY_TRIPOSG,
//  IK_PARITY_TRIPOSG_SCRIBBLE, IK_PARITY_TRIPOSG_VAE), and the floor records (IK_PARITY_TRIPOSG_FLOOR,
//  IK_PARITY_TRIPOSG_FLOOR_DIT, IK_PARITY_TRIPOSG_FLOOR_SAMPLING, IK_PARITY_TRIPOSG_SCRIBBLE_FLOOR,
//  IK_PARITY_TRIPOSG_SCRIBBLE_FLOOR_SAMPLING), all from `run_reference.py`, and skip without them.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXTripoSGTests: XCTestCase {

    private let separationBar = 0.99

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    // MARK: - Helpers

    /// A 32-wide transformer of 5 blocks (blocks 0 and 1 push, 2 is the middle, 3 and 4 pop) over 6 latent
    /// tokens of 8 channels, and a 16-wide autoencoder.
    private func tinyConfiguration(scribble: Bool = false) -> NFKMLXTripoSGConfiguration {
        var configuration = NFKMLXTripoSGConfiguration()
        configuration.width = 32
        configuration.heads = 4
        configuration.layers = 5
        configuration.latentChannels = 8
        configuration.conditionWidth = scribble ? 12 : 16
        configuration.secondConditionWidth = scribble ? 16 : nil
        configuration.frequencies = 3
        configuration.autoencoderHeads = 2
        configuration.encoderWidth = 16
        configuration.encoderLayers = 1
        configuration.decoderWidth = 16
        configuration.decoderLayers = 2
        configuration.tokens = 6
        return configuration
    }

    /// Every parameter of `module` drawn uniformly in ±`scale`, in sorted key order from `seed`.
    private func randomize(_ module: Module, scale: Float, seed: UInt64) {
        MLXRandom.seed(seed)
        let drawn = module.parameters().flattened().sorted { $0.0 < $1.0 }.map { key, value in
            (key, MLXRandom.uniform(low: -scale, high: scale, value.shape))
        }
        module.update(parameters: ModuleParameters.unflattened(drawn))
        eval(module)
    }

    /// Zeroes every bias and multiplies each head norm's gain by `headGain`. The attention then picks among its
    /// keys instead of averaging them, and no offset shared by a mechanism and its control hides their difference.
    private func sharpen(_ module: Module, headGain: Float) {
        let adjusted = module.parameters().flattened().map { key, value -> (String, MLXArray) in
            if key.hasSuffix(".bias") {
                return (key, MLXArray.zeros(like: value))
            }
            if key.hasSuffix("norm_q.weight") || key.hasSuffix("norm_k.weight") {
                return (key, value * headGain)
            }
            return (key, value)
        }
        module.update(parameters: ModuleParameters.unflattened(adjusted))
        eval(module)
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.asType(.float32).reshaped([-1]).asArray(Float.self), y = b.asType(.float32).reshaped([-1]).asArray(Float.self)
        XCTAssertEqual(x.count, y.count)
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0 ..< min(x.count, y.count) {
            dot += Double(x[i]) * Double(y[i]); na += Double(x[i]) * Double(x[i]); nb += Double(y[i]) * Double(y[i])
        }
        return dot / (na.squareRoot() * nb.squareRoot() + 1e-30)
    }

    private func maximumDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a.asType(.float32) - b.asType(.float32)).max().item(Float.self)
    }

    /// Writes a measured figure to standard error, unbuffered, so a later crash in the process keeps it.
    private func report(_ line: String) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
    }

    /// Softmax attention of one head's queries `[B, L, D]` over keys and values `[B, M, D]`.
    private func head(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        let scale = 1 / Float(q.dim(-1)).squareRoot()
        return matmul(softmax(matmul(q, k.transposed(0, 2, 1)) * scale, axis: -1, precise: true), v)
    }

    private func temporaryDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("NFKMLXTripoSGTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func envPath(_ key: String) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set \(key)")
        }
        return URL(fileURLWithPath: path)
    }

    // MARK: - Attention layout

    func testSelfAttentionCutsTheConcatenatedProjectionsIntoOneSpanPerHead() throws {
        let attention = NFKTripoSGAttention(width: 32, heads: 4, contextWidth: nil, headNorm: false)
        randomize(attention, scale: 0.4, seed: 1)
        let x = MLXRandom.normal([1, 5, 32], key: MLXRandom.key(2))
        let (q, k, v) = (attention.toQ(x), attention.toK(x), attention.toV(x))
        let all = concatenated([q, k, v], axis: -1)
        var interleaved = [MLXArray](), plain = [MLXArray]()
        for h in 0 ..< 4 {
            let span = all[.ellipsis, (h * 24) ..< ((h + 1) * 24)]
            interleaved.append(head(span[.ellipsis, 0 ..< 8], span[.ellipsis, 8 ..< 16], span[.ellipsis, 16 ..< 24]))
            let columns = (h * 8) ..< ((h + 1) * 8)
            plain.append(head(q[.ellipsis, columns], k[.ellipsis, columns], v[.ellipsis, columns]))
        }
        let output = attention(x)
        let expected = attention.toOut[0](concatenated(interleaved, axis: -1))
        let control = attention.toOut[0](concatenated(plain, axis: -1))
        let (agreement, separation) = (cosine(output, expected), cosine(output, control))
        report("TripoSG interleaved self-attention agreement \(agreement), plain-split control \(separation)")
        XCTAssertGreaterThan(agreement, 0.999999)
        XCTAssertLessThan(separation, separationBar)
    }

    func testCrossAttentionSplitsQueriesPlainlyAndKeysValuesPerHead() throws {
        let attention = NFKTripoSGAttention(width: 32, heads: 4, contextWidth: 16, headNorm: false)
        randomize(attention, scale: 0.4, seed: 3)
        let x = MLXRandom.normal([1, 5, 32], key: MLXRandom.key(4))
        let context = MLXRandom.normal([1, 7, 16], key: MLXRandom.key(5))
        let (q, k, v) = (attention.toQ(x), attention.toK(context), attention.toV(context))
        let pairs = concatenated([k, v], axis: -1)
        var interleaved = [MLXArray](), plain = [MLXArray]()
        for h in 0 ..< 4 {
            let columns = (h * 8) ..< ((h + 1) * 8)
            let span = pairs[.ellipsis, (h * 16) ..< ((h + 1) * 16)]
            interleaved.append(head(q[.ellipsis, columns], span[.ellipsis, 0 ..< 8], span[.ellipsis, 8 ..< 16]))
            plain.append(head(q[.ellipsis, columns], k[.ellipsis, columns], v[.ellipsis, columns]))
        }
        let output = attention(x, context: context)
        let (agreement, separation) = (cosine(output, attention.toOut[0](concatenated(interleaved, axis: -1))),
                                       cosine(output, attention.toOut[0](concatenated(plain, axis: -1))))
        report("TripoSG interleaved cross-attention agreement \(agreement), plain-split control \(separation)")
        XCTAssertGreaterThan(agreement, 0.999999)
        XCTAssertLessThan(separation, separationBar)
    }

    func testHeadNormScalesEachHeadToUnitRootMeanSquareTimesItsGain() throws {
        let norm = NFKTripoSGHeadNorm(width: 8)
        randomize(norm, scale: 2, seed: 6)
        let x = MLXRandom.normal([1, 3, 4, 8], key: MLXRandom.key(7)) * 3
        let expected = x / sqrt(mean(x * x, axis: -1, keepDims: true) + 1e-6) * norm.weight
        XCTAssertLessThan(maximumDifference(norm(x), expected), 1e-5)
    }

    // MARK: - Transformer

    func testTheTimestepTokenReadsSinesFirstOnTheThousandScale() throws {
        let width = 32, half = 16
        let times: [Float] = [20, 500, 980]
        let sinusoid = NFKTripoSGTimestepEmbedding.sinusoid(MLXArray(times), width: width)
        func table(sinesFirst: Bool, scale: Double, divisor: Double) -> MLXArray {
            var rows = [Float]()
            for t in times {
                let arguments = (0 ..< half).map { Double(t) * scale * exp(-log(10000.0) * Double($0) / divisor) }
                let sines = arguments.map { Float(sin($0)) }, cosines = arguments.map { Float(cos($0)) }
                rows += sinesFirst ? sines + cosines : cosines + sines
            }
            return MLXArray(rows).reshaped([times.count, width])
        }
        let expected = table(sinesFirst: true, scale: 1, divisor: Double(half))
        XCTAssertEqual(maximumDifference(sinusoid, expected), 0)
        let controls = [("cosines first", table(sinesFirst: false, scale: 1, divisor: Double(half))),
                        ("unit time scale", table(sinesFirst: true, scale: 1.0 / 1000, divisor: Double(half))),
                        ("shifted divisor", table(sinesFirst: true, scale: 1, divisor: Double(half - 1)))]
        for (name, control) in controls {
            let separation = cosine(sinusoid, control)
            report("TripoSG timestep sinusoid against the \(name) control \(separation)")
            XCTAssertLessThan(separation, separationBar, name)
        }
    }

    func testTheTimestepTokenChangesTheVelocityAndIsDropped() throws {
        let configuration = tinyConfiguration()
        let net = NFKMLXTripoSGTransformer(configuration)
        randomize(net, scale: 1, seed: 8)
        sharpen(net, headGain: 30)
        let x = MLXRandom.normal([1, 6, 8], key: MLXRandom.key(9))
        let condition = MLXRandom.normal([1, 5, 16], key: MLXRandom.key(10))
        let early = net(x, timestep: MLXArray([Float(980)]), condition: condition)
        let late = net(x, timestep: MLXArray([Float(20)]), condition: condition)
        XCTAssertEqual(early.shape, [1, 6, 8])
        let separation = cosine(early, late)
        report("TripoSG velocity at t 980 against t 20 \(separation)")
        XCTAssertLessThan(separation, separationBar)
    }

    func testLongSkipsJoinTheMostRecentPushedOutputFirst() throws {
        let configuration = tinyConfiguration()
        let net = NFKMLXTripoSGTransformer(configuration)
        randomize(net, scale: 1, seed: 11)
        sharpen(net, headGain: 30)
        let x = MLXRandom.normal([1, 6, 8], key: MLXRandom.key(12))
        let t = MLXArray([Float(500)])
        let conditions = NFKTripoSGConditions(first: MLXRandom.normal([1, 5, 16], key: MLXRandom.key(13)))
        let output = net(x, timestep: t, condition: conditions.first)
        func manual(lastInFirstOut: Bool) -> MLXArray {
            let h = concatenated([net.timeProjection(t, width: 32, dtype: .float32), net.projIn(x)], axis: 1)
            let b0 = net.blocks[0](h, conditions: conditions, skip: nil)
            let b1 = net.blocks[1](b0, conditions: conditions, skip: nil)
            let b2 = net.blocks[2](b1, conditions: conditions, skip: nil)
            let b3 = net.blocks[3](b2, conditions: conditions, skip: lastInFirstOut ? b1 : b0)
            let b4 = net.blocks[4](b3, conditions: conditions, skip: lastInFirstOut ? b0 : b1)
            return net.projOut(net.normOut(b4)[0..., 1...])
        }
        let (agreement, separation) = (cosine(output, manual(lastInFirstOut: true)), cosine(output, manual(lastInFirstOut: false)))
        report("TripoSG skip order agreement \(agreement), first-in-first-out control \(separation)")
        XCTAssertGreaterThan(agreement, 0.9999999)
        XCTAssertLessThan(separation, separationBar)
    }

    func testTheSkipJoinProjectsBeforeItNormalizes() throws {
        let block = NFKTripoSGBlock(tinyConfiguration(), skips: true)
        randomize(block, scale: 0.4, seed: 14)
        let h = MLXRandom.normal([1, 7, 32], key: MLXRandom.key(15)), skip = MLXRandom.normal([1, 7, 32], key: MLXRandom.key(16))
        guard let linear = block.skipLinear, let norm = block.skipNorm else {
            return XCTFail("a skip block holds its projection and norm")
        }
        let joined = block.joined(h, skip: skip)
        let expected = norm(linear(concatenated([skip, h], axis: -1)))
        let streamFirst = norm(linear(concatenated([h, skip], axis: -1)))
        XCTAssertLessThan(maximumDifference(joined, expected), 1e-5)
        let separation = cosine(joined, streamFirst)
        report("TripoSG skip join against the stream-first control \(separation)")
        XCTAssertLessThan(separation, separationBar)
    }

    func testScribbleCrossAttentionsReadTheSameStreamInParallelAtTheirConfidences() throws {
        let configuration = tinyConfiguration(scribble: true)
        let block = NFKTripoSGBlock(configuration, skips: false)
        randomize(block, scale: 0.4, seed: 17)
        sharpen(block, headGain: 30)
        guard let attn22 = block.attn22, let norm22 = block.norm22 else {
            return XCTFail("a scribble block holds its second cross-attention")
        }
        // A small stream next to the text attention's output, so the second attention's input depends on
        // whether it reads the stream before or after that output.
        let x = 0.1 * MLXRandom.normal([1, 7, 32], key: MLXRandom.key(18))
        let text = MLXRandom.normal([1, 4, 12], key: MLXRandom.key(19)), image = MLXRandom.normal([1, 5, 16], key: MLXRandom.key(20))
        let conditions = NFKTripoSGConditions(first: text, second: image, firstScale: 1, secondScale: 0.4)
        let output = block(x, conditions: conditions, skip: nil)
        let h = x + block.attn1(block.norm1(x))
        let parallel = h + block.attn2(block.norm2(h), context: text) * 1 + attn22(norm22(h), context: image) * 0.4
        let afterText = h + block.attn2(block.norm2(h), context: text)
        let sequential = afterText + attn22(norm22(afterText), context: image) * 0.4
        let expected = parallel + block.ff(block.norm3(parallel))
        let control = sequential + block.ff(block.norm3(sequential))
        let (agreement, separation) = (cosine(output, expected), cosine(output, control))
        report("TripoSG scribble parallel cross-attention agreement \(agreement), sequential control \(separation)")
        XCTAssertGreaterThan(agreement, 0.9999999)
        XCTAssertLessThan(separation, separationBar)
        let silent = block(x, conditions: NFKTripoSGConditions(first: text * 5, second: image, firstScale: 0, secondScale: 0.4), skip: nil)
        XCTAssertLessThan(maximumDifference(silent, block(x, conditions: NFKTripoSGConditions(first: text, second: image, firstScale: 0,
                                                                                              secondScale: 0.4), skip: nil)), 1e-5)
    }

    // MARK: - Streaming

    /// Writes `net`'s parameters as a release's `transformer/diffusion_pytorch_model.safetensors`.
    private func writeRelease(_ net: NFKMLXTripoSGTransformer, into directory: URL) throws -> URL {
        let folder = directory.appendingPathComponent("transformer")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let arrays = Dictionary(uniqueKeysWithValues: net.parameters().flattened())
        try MLX.save(arrays: arrays, url: folder.appendingPathComponent("diffusion_pytorch_model.safetensors"))
        return folder
    }

    func testAStreamedTransformerComputesWhatAResidentOneDoes() throws {
        let configuration = tinyConfiguration()
        let source = NFKMLXTripoSGTransformer(configuration)
        randomize(source, scale: 0.3, seed: 21)
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let folder = try writeRelease(source, into: directory)

        let resident = NFKMLXTripoSGTransformer(configuration)
        try NFKMLXTripoSGPipeline.loadTransformer(into: resident, from: folder, dtype: .float32, streamed: [], bits: nil, groupSize: 64)
        let streamed = NFKMLXTripoSGTransformer(configuration)
        try NFKMLXTripoSGPipeline.loadTransformer(into: streamed, from: folder, dtype: .float32, streamed: [1, 3, 4], bits: nil, groupSize: 64)
        XCTAssertNil(resident.layerStream)
        XCTAssertEqual(streamed.layerStream?.layers, [1, 3, 4])

        let x = MLXRandom.normal([2, 6, 8], key: MLXRandom.key(22))
        let t = MLXArray([Float(1000), Float(1000)])
        let condition = MLXRandom.normal([2, 5, 16], key: MLXRandom.key(23))
        let expected = resident(x, timestep: t, condition: condition)
        for pass in 0 ..< 2 {
            let output = streamed(x, timestep: t, condition: condition)
            try streamed.verifyStream()
            let difference = maximumDifference(output, expected)
            report("TripoSG streamed pass \(pass) largest difference from resident \(difference)")
            XCTAssertEqual(difference, 0)
        }
        XCTAssertEqual(maximumDifference(source(x, timestep: t, condition: condition), expected), 0)
    }

    func testTheTransformerFootprintCountsEachBlockInPassOrder() throws {
        let configuration = tinyConfiguration()
        let source = NFKMLXTripoSGTransformer(configuration)
        let directory = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let folder = try writeRelease(source, into: directory)
        let footprint = try NFKMLXTripoSGPipeline.transformerFootprint(directory: folder, dtype: .float32)
        let blockBytes = source.blocks.map { block in block.parameters().flattened().reduce(0) { $0 + $1.1.nbytes } }
        XCTAssertEqual(footprint.layerBytes, blockBytes)
        XCTAssertEqual(footprint.bytes, source.parameters().flattened().reduce(0) { $0 + $1.1.nbytes })
        let half = try NFKMLXTripoSGPipeline.transformerFootprint(directory: folder, dtype: .bfloat16)
        XCTAssertEqual(half.layerBytes, blockBytes.map { $0 / 2 })
    }

    // MARK: - Autoencoder

    func testTheFrequencyEmbeddingLeadsWithTheCoordinatesCoordinateMajor() throws {
        let points = MLXArray([Float(0.1), -0.2, 0.3]).reshaped([1, 3])
        let embedded = NFKTripoSGFrequencyEmbedding.embed(points, frequencies: 3)
        let coordinates: [Float] = [0.1, -0.2, 0.3], factors: [Float] = [1, 2, 4]
        let scaled = coordinates.flatMap { c in factors.map { c * $0 } }
        let expected = MLXArray(coordinates + scaled.map { sin($0) } + scaled.map { cos($0) }).reshaped([1, 21])
        XCTAssertEqual(embedded.shape, [1, 21])
        XCTAssertLessThan(maximumDifference(embedded, expected), 1e-6)
        let frequencyMajor = factors.flatMap { f in coordinates.map { $0 * f } }
        let control = MLXArray(coordinates + frequencyMajor.map { sin($0) } + frequencyMajor.map { cos($0) }).reshaped([1, 21])
        XCTAssertGreaterThan(maximumDifference(embedded, control), 1e-2)
    }

    func testTheDecoderCacheReadsWhatTheContextPathComputesInAnyChunking() throws {
        let configuration = tinyConfiguration()
        let vae = NFKMLXTripoSGAutoencoder(configuration)
        randomize(vae, scale: 0.4, seed: 24)
        let latents = MLXRandom.normal([1, 6, 8], key: MLXRandom.key(25))
        let points = MLXRandom.uniform(low: Float(-1), high: Float(1), [1, 10, 3], key: MLXRandom.key(26))
        let cache = vae.cache(latents)
        let whole = vae.logits(points, cache: cache)
        XCTAssertEqual(whole.shape, [1, 10])
        XCTAssertEqual(whole.dtype, .float32)
        let chunked = concatenated([vae.logits(points[0..., 0 ..< 3], cache: cache), vae.logits(points[0..., 3...], cache: cache)], axis: 1)
        XCTAssertLessThan(maximumDifference(whole, chunked), 1e-6)
        guard let cross = vae.decoder.blocks.last else {
            return XCTFail("the decoder ends in a cross block")
        }
        let features = vae.decoderFeatures(latents).features
        let query = vae.decoder.projQuery(NFKTripoSGFrequencyEmbedding.embed(points, frequencies: 3))
        let direct = -vae.decoder.projOut(vae.decoder.normOut(cross(query, context: features))).squeezed(axis: -1)
        XCTAssertLessThan(maximumDifference(whole, direct), 1e-5)
    }

    func testFarthestPointSamplingStartsAtTheFirstPointAndTakesTheFirstOfATie() throws {
        let line: [Float] = [0, 0, 0, 1, 0, 0, 3, 0, 0, 10, 0, 0]
        XCTAssertEqual(NFKTripoSGFarthestPoints.sample(line, count: 4), [0, 3, 2, 1])
        let square: [Float] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0]
        XCTAssertEqual(NFKTripoSGFarthestPoints.sample(square, count: 3), [0, 3, 1])
    }

    func testThePosteriorSampleClampsTheLogVariance() throws {
        let moments = MLXArray([Float(1), 2, 40, -40]).reshaped([1, 1, 4])
        let noise = MLXArray([Float(1), 1]).reshaped([1, 1, 2])
        let sample = NFKMLXTripoSGAutoencoder.sample(moments: moments, noise: noise).asArray(Float.self)
        XCTAssertEqual(sample[0], 1 + exp(10), accuracy: 1e-1)
        XCTAssertEqual(sample[1], 2 + exp(-15), accuracy: 1e-6)
    }

    // MARK: - Sampler

    func testTheScheduleRunsFromOneToZeroOnTheThousandScale() throws {
        let sampling = NFKMLXTripoSGSampling.base
        let sigmas = sampling.sigmas, timesteps = sampling.timesteps
        XCTAssertEqual(sigmas.count, 51)
        XCTAssertEqual(sigmas.first, 1)
        XCTAssertEqual(sigmas.last, 0)
        XCTAssertEqual(timesteps.count, 50)
        XCTAssertEqual(timesteps[0], 1000)
        XCTAssertEqual(timesteps[1], 980, accuracy: 1e-3)
        XCTAssertEqual(timesteps[49], 20, accuracy: 1e-3)
        XCTAssertEqual(NFKMLXTripoSGSampling.scribble.timesteps.count, 16)
    }

    func testGuidanceStacksTheUnconditionalHalfFirstAndStepsTowardTheVelocity() throws {
        var sampling = NFKMLXTripoSGSampling()
        sampling.steps = 4
        sampling.guidance = 7
        let noise = MLXArray.zeros([1, 2, 3])
        var batches = [Int]()
        let latents = sampling.sample(noise, velocity: { x, t in
            batches.append(x.dim(0))
            XCTAssertEqual(t.dim(0), x.dim(0))
            return concatenated([MLXArray.zeros([1, 2, 3]), MLXArray.ones([1, 2, 3])], axis: 0)
        })
        XCTAssertEqual(batches, [2, 2, 2, 2])
        XCTAssertLessThan(maximumDifference(latents, MLXArray.ones([1, 2, 3]) * 7), 1e-5)
        sampling.guidance = 0
        let unguided = sampling.sample(noise, velocity: { x, _ in
            XCTAssertEqual(x.dim(0), 1)
            return MLXArray.ones([1, 2, 3]) * -1
        })
        XCTAssertLessThan(maximumDifference(unguided, MLXArray.ones([1, 2, 3]) * -1), 1e-5)
    }

    // MARK: - Release reader

    private let baseIndex: [String: Any] = [
        "_class_name": "TripoSGPipeline", "_diffusers_version": "0.30.3",
        "feature_extractor_dinov2": ["transformers", "BitImageProcessor"], "image_encoder_dinov2": ["transformers", "Dinov2Model"],
        "scheduler": ["triposg.schedulers.scheduling_rectified_flow", "RectifiedFlowScheduler"],
        "transformer": ["triposg.models.transformers.triposg_transformer", "TripoSGDiTModel"],
        "vae": ["triposg.models.autoencoders.autoencoder_kl_triposg", "TripoSGVAEModel"],
    ]
    private let baseTransformer: [String: Any] = [
        "_class_name": "TripoSGDiTModel", "_diffusers_version": "0.30.3", "cross_attention_dim": 1024, "in_channels": 64,
        "num_attention_heads": 16, "num_layers": 21, "width": 2048,
    ]
    private let baseVAE: [String: Any] = [
        "_class_name": "Tripo2VAEModel", "_diffusers_version": "0.30.3", "embed_frequency": 8, "embed_include_pi": false,
        "embedding_type": "frequency", "in_channels": 3, "latent_channels": 64, "num_attention_heads": 8, "num_layers_decoder": 16,
        "num_layers_encoder": 8, "width_decoder": 1024, "width_encoder": 512,
    ]
    private let scheduler: [String: Any] = [
        "_class_name": "RectifiedFlowScheduler", "_diffusers_version": "0.30.3", "num_train_timesteps": 1000, "shift": 1,
        "use_dynamic_shifting": false,
    ]
    private let processor: [String: Any] = [
        "crop_size": ["height": 224, "width": 224], "do_center_crop": true, "do_convert_rgb": true, "do_normalize": true,
        "do_rescale": true, "do_resize": true, "image_mean": [0.485, 0.456, 0.406], "image_processor_type": "BitImageProcessor",
        "image_std": [0.229, 0.224, 0.225], "resample": 3, "rescale_factor": 0.00392156862745098, "size": ["shortest_edge": 256],
    ]
    private let dinov2: [String: Any] = [
        "apply_layernorm": true, "architectures": ["Dinov2Model"], "hidden_act": "gelu", "hidden_size": 1024, "image_size": 518,
        "layer_norm_eps": 1e-06, "layerscale_value": 1.0, "mlp_ratio": 4, "model_type": "dinov2", "num_attention_heads": 16,
        "num_channels": 3, "num_hidden_layers": 24, "patch_size": 14, "qkv_bias": true, "use_swiglu_ffn": false,
    ]

    /// A release directory of configurations alone, each file `edits` replaces written in its place.
    private func release(scribble: Bool = false, edits: [String: [String: Any]] = [:]) throws -> URL {
        let directory = try temporaryDirectory()
        var files: [String: [String: Any]] = [
            "model_index.json": baseIndex, "transformer/config.json": baseTransformer, "vae/config.json": baseVAE,
            "scheduler/scheduler_config.json": scheduler, "feature_extractor_dinov2/preprocessor_config.json": processor,
            "image_encoder_dinov2/config.json": dinov2,
        ]
        if scribble {
            var index = baseIndex
            index["_class_name"] = "TripoSGScribblePipeline"
            index["text_encoder"] = ["transformers", "CLIPTextModelWithProjection"]
            index["tokenizer"] = ["transformers", "CLIPTokenizer"]
            var transformer = baseTransformer
            transformer["cross_attention_dim"] = 768
            transformer["use_cross_attention_2"] = true
            transformer["cross_attention_2_dim"] = 1024
            var vae = baseVAE
            vae["_class_name"] = "TripoSGVAEModel"
            files["model_index.json"] = index
            files["transformer/config.json"] = transformer
            files["vae/config.json"] = vae
            files["text_encoder/config.json"] = [
                "architectures": ["CLIPTextModelWithProjection"], "hidden_act": "quick_gelu", "hidden_size": 768,
                "intermediate_size": 3072, "max_position_embeddings": 77, "num_attention_heads": 12, "num_hidden_layers": 12,
                "projection_dim": 768, "vocab_size": 49408,
            ]
        }
        for (name, contents) in edits {
            files[name] = contents
        }
        for (name, contents) in files {
            let url = directory.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: contents).write(to: url)
        }
        return directory
    }

    private func assertRefused(_ edits: [String: [String: Any]], scribble: Bool = false, _ reason: String) throws {
        let directory = try release(scribble: scribble, edits: edits)
        defer { try? FileManager.default.removeItem(at: directory) }
        XCTAssertThrowsError(try NFKMLXTripoSGRelease(directoryURL: directory), reason)
    }

    func testTheReaderReadsBothReleases() throws {
        let base = try release()
        defer { try? FileManager.default.removeItem(at: base) }
        let image = try NFKMLXTripoSGRelease(directoryURL: base)
        XCTAssertEqual(image.variant, .base)
        XCTAssertEqual(image.configuration, .base)
        XCTAssertEqual(image.sampling, .base)
        let scribble = try release(scribble: true)
        defer { try? FileManager.default.removeItem(at: scribble) }
        let sketch = try NFKMLXTripoSGRelease(directoryURL: scribble)
        XCTAssertEqual(sketch.variant, .scribble)
        XCTAssertEqual(sketch.configuration, .scribble)
        XCTAssertEqual(sketch.sampling, .scribble)
        XCTAssertEqual(sketch.textEncoder?.width, 768)
    }

    func testTheReaderRefusesWhatThePortDoesNotRead() throws {
        var transformer = baseTransformer
        transformer["use_rope"] = true
        try assertRefused(["transformer/config.json": transformer], "an unknown transformer field")
        var index = baseIndex
        index["_class_name"] = "TripoSGMultiViewPipeline"
        try assertRefused(["model_index.json": index], "another pipeline")
        index = baseIndex
        index["image_encoder_clip"] = ["transformers", "CLIPVisionModel"]
        try assertRefused(["model_index.json": index], "an extra component")
        var vae = baseVAE
        vae["_class_name"] = "AutoencoderKL"
        try assertRefused(["vae/config.json": vae], "another autoencoder")
        vae = baseVAE
        vae["embed_include_pi"] = true
        try assertRefused(["vae/config.json": vae], "a frequency embedding with π")
        var schedule = scheduler
        schedule["use_dynamic_shifting"] = true
        try assertRefused(["scheduler/scheduler_config.json": schedule], "dynamic shifting")
        var processing = processor
        processing["size"] = ["shortest_edge": 518]
        try assertRefused(["feature_extractor_dinov2/preprocessor_config.json": processing], "another processor size")
        var encoder = dinov2
        encoder["use_swiglu_ffn"] = true
        try assertRefused(["image_encoder_dinov2/config.json": encoder], "a SwiGLU DINOv2")
        transformer = baseTransformer
        transformer["use_cross_attention_2"] = true
        transformer["cross_attention_2_dim"] = 1024
        try assertRefused(["transformer/config.json": transformer], "a second cross-attention the image pipeline does not feed")
    }

    // MARK: - DINOv2

    func testDINOv2ResamplesItsPositionTableToTheInputGridOnce() throws {
        var configuration = NFKMLXDinov2Configuration()
        configuration.width = 16
        configuration.depth = 1
        configuration.heads = 2
        configuration.patchSize = 2
        configuration.imageSize = 8
        let model = NFKMLXDinov2Model(configuration)
        randomize(model, scale: 0.3, seed: 27)
        let trained = model.positions(rows: 4, columns: 4)
        XCTAssertEqual(maximumDifference(trained, model.embeddings.positions), 0)
        let resampled = model.positions(rows: 2, columns: 3)
        XCTAssertEqual(resampled.shape, [1, 7, 16])
        let grid = model.embeddings.positions[0, 1...].asArray(Float.self)
        let values = NFKMLXBicubic.torchResize(grid, rows: 4, columns: 4, channels: 16, height: 2, width: 3)
        let expected = MLXArray(values, [1, 6, 16])
        XCTAssertEqual(maximumDifference(resampled[0..., 1...], expected), 0)
        XCTAssertEqual(maximumDifference(resampled[0..., 0 ..< 1], model.embeddings.positions[0..., 0 ..< 1]), 0)
        let output = model(MLXRandom.normal([1, 4, 6, 3], key: MLXRandom.key(28)))
        XCTAssertEqual(output.shape, [1, 7, 16])
    }

    // MARK: - Parity (records from run_reference.py)

    // Seam names follow the oracle's record (design §10).
    private enum Seam {
        static let dinoPixels = "dino.pixel_values", dinoPositions = "dino.pos", dinoEmbeddings = "dino.embeddings", condition = "cond"
        static let dinoLayers = [0, 11, 23]
        static let noise = "noise", timesteps = "timesteps", sigmas = "sigmas", conditionPair = "cond2", latentsFinal = "latents_final"
        static let recordedCalls = [0, 1, 2, 49], recordedScribbleCalls = [0, 1, 15]
        static let transformerSeams = ["temb", "proj_in", "block0", "block9", "block10", "block11.skip", "block11", "block20", "norm_out"]
        static let postQuant = "post_quant", features = "kv", probePoints = "probe.points", probeEmbedding = "probe.embed",
                   probeLogits = "probe.logits"
        static func call(_ index: Int, _ name: String) -> String { "call\(index).\(name)" }
    }

    private func record(_ key: String) throws -> [String: MLXArray] {
        try MLX.loadArrays(url: try envPath(key))
    }

    private func array(_ record: [String: MLXArray], _ name: String) throws -> MLXArray {
        guard let value = record[name] else {
            throw XCTSkip("the record has no \(name)")
        }
        return value
    }

    /// A sampling floor record's float64 chain: its latents after each step, and the velocity each step took,
    /// (latents after step K − latents before it) / (σK − σK+1), the latents before step 0 being `noise`.
    private struct FloatChain {
        let latents: [Double], noise: [Double], sigmas: [Double]

        func after(_ step: Int) -> [Double] {
            Array(latents[(step * noise.count) ..< ((step + 1) * noise.count)])
        }

        func velocity(_ step: Int) -> [Double] {
            let (before, after) = (step == 0 ? noise : self.after(step - 1), self.after(step))
            let size = sigmas[step] - sigmas[step + 1]
            var velocity = [Double](repeating: 0, count: noise.count)
            var index = 0
            while index < velocity.count {
                velocity[index] = (after[index] - before[index]) / size
                index += 1
            }
            return velocity
        }
    }

    private func floatChain(_ floors: [String: MLXArray], _ parity: [String: MLXArray]) throws -> FloatChain {
        let latents = try NFKMLXTripoSGFloors.exact(floors, Seam.latentsFinal + ".steps")
        return FloatChain(latents: latents, noise: NFKMLXTripoSGFloors.doubles(try array(parity, Seam.noise)),
                          sigmas: NFKMLXTripoSGFloors.doubles(try array(parity, Seam.sigmas)))
    }

    /// Holds the sampler's latents after each recorded step, and the velocity it took, to the float64 chain's.
    private func assertWithinChain(_ seams: [String: MLXArray], _ chain: FloatChain, _ parity: [String: MLXArray], calls: [Int],
                                   file: StaticString = #filePath, line: UInt = #line) throws {
        for call in calls {
            for (name, exact) in [("guided", chain.velocity(call)), ("latents_after", chain.after(call))] {
                guard let ours = seams[Seam.call(call, name)] else {
                    return XCTFail("the sampler reported no \(Seam.call(call, name))", file: file, line: line)
                }
                assertWithinTripoSGFloor(Seam.call(call, name), ours, recorded: try array(parity, Seam.call(call, name)), exact: exact,
                                         file: file, line: line)
            }
        }
    }

    /// Reports each step's latents and velocity against the float64 chain, the floor being the reference's float32
    /// chain `reference` (`latents_final.steps32`) at the same step.
    private func reportEveryStep(_ seams: [String: MLXArray], _ chain: FloatChain, reference: MLXArray) {
        let recorded = FloatChain(latents: NFKMLXTripoSGFloors.doubles(reference), noise: chain.noise, sigmas: chain.sigmas)
        var step = 0
        while let latents = seams[Seam.call(step, "latents_after")], let guided = seams[Seam.call(step, "guided")] {
            for (name, ours, exact, floor) in [("latents_after", latents, chain.after(step), recorded.after(step)),
                                               ("guided", guided, chain.velocity(step), recorded.velocity(step))] {
                let port = NFKMLXTripoSGFloors.doubles(ours)
                let gap = NFKMLXTripoSGFloors.separation(port, exact)
                let reach = NFKMLXTripoSGFloors.separation(floor, exact)
                let size = NFKMLXTripoSGFloors.magnitude(exact)
                NFKMLXTripoSGFloors.report("TripoSG chain step \(step) \(name): port \(gap), reference \(reach), ratio \(gap / reach); "
                                           + "magnitude port \(NFKMLXTripoSGFloors.magnitude(port) / size - 1), "
                                           + "reference \(NFKMLXTripoSGFloors.magnitude(floor) / size - 1)")
            }
            step += 1
        }
    }

    private func pipeline(_ key: String) throws -> NFKMLXTripoSGPipeline {
        try NFKMLXTripoSGPipeline(directoryURL: try envPath(key), birefnetWeightsURL: nil,
                                  options: NFKMLXTripoSGLoadOptions(residency: .staged))
    }

    func testTheScheduleMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_TRIPOSG")
        let sampling = NFKMLXTripoSGSampling.base
        XCTAssertEqual(MLXArray(sampling.timesteps).asArray(Float.self), try array(reference, Seam.timesteps).asArray(Float.self))
        XCTAssertEqual(MLXArray(sampling.sigmas).asArray(Float.self), try array(reference, Seam.sigmas).asArray(Float.self))
    }

    func testDINOv2MatchesTheRecord() throws {
        let reference = try record("IK_PARITY_TRIPOSG")
        let directory = try envPath("IK_VAL_TRIPOSG").appendingPathComponent("image_encoder_dinov2")
        let configuration = try NFKMLXDinov2Configuration(fromHuggingFace: directory.appendingPathComponent("config.json"))
        let model = try NFKMLXDinov2.model(directoryURL: directory, configuration: configuration)
        let pixels = try array(reference, Seam.dinoPixels).transposed(0, 2, 3, 1)
        let floors = try record("IK_PARITY_TRIPOSG_FLOOR")
        let (output, trace) = model.forward(pixels, tracing: Set(Seam.dinoLayers))
        try assertWithinTripoSGFloor(Seam.dinoPositions, trace.positions!, floors, reference)
        try assertWithinTripoSGFloor(Seam.dinoEmbeddings, trace.embeddings!, floors, reference)
        for layer in Seam.dinoLayers {
            try assertWithinTripoSGFloor("dino.layer\(layer)", trace.layers[layer]!, floors, reference)
        }
        try assertWithinTripoSGFloor(Seam.condition, output, floors, reference)
    }

    func testTheTransformersRecordedCallsMatchTheRecord() throws {
        let reference = try record("IK_PARITY_TRIPOSG")
        let pipeline = try pipeline("IK_VAL_TRIPOSG")
        let floors = try record("IK_PARITY_TRIPOSG_FLOOR_DIT")
        let pair = try array(reference, Seam.conditionPair)
        let conditions = NFKTripoSGConditions(first: pair)
        try pipeline.staging.use(pipeline.transformer) { net in
            for call in Seam.recordedCalls {
                guard reference[Seam.call(call, "x")] != nil else { continue }
                var seams = [String: MLXArray]()
                var observer: ((String, MLXArray) -> Void)?
                if call == 0 {
                    observer = { name, value in seams[name] = value }
                }
                let out = net.forward(try array(reference, Seam.call(call, "x")), timestep: try array(reference, Seam.call(call, "t")),
                                      conditions: conditions, observe: observer)
                try assertWithinTripoSGFloor(Seam.call(call, "out"), out, floors, reference)
                for name in call == 0 ? Seam.transformerSeams : [] {
                    guard let ours = seams[name] else { continue }
                    try assertWithinTripoSGFloor(Seam.call(0, name), ours, floors, reference)
                }
            }
        }
    }

    func testTheSamplerMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_TRIPOSG")
        let pipeline = try pipeline("IK_VAL_TRIPOSG")
        let floors = try record("IK_PARITY_TRIPOSG_FLOOR_SAMPLING")
        let chain = try floatChain(floors, reference)
        let condition = NFKMLXTripoSGCondition(image: try array(reference, Seam.condition))
        var seams = [String: MLXArray]()
        let latents = try pipeline.sample(noise: try array(reference, Seam.noise), condition: condition, sampling: nil, promptConfidence: 1,
                                          scribbleConfidence: 1, observe: { step, name, value in
                                              if Seam.recordedCalls.contains(step) { seams[Seam.call(step, name)] = value }
                                          }, observeTransformer: nil)
        try assertWithinChain(seams, chain, reference, calls: Seam.recordedCalls)
        try assertWithinTripoSGFloor(Seam.latentsFinal, latents, floors, reference)
    }

    func testTheDecoderMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_TRIPOSG")
        let release = try NFKMLXTripoSGRelease(directoryURL: try envPath("IK_VAL_TRIPOSG"))
        let vae = NFKMLXTripoSGAutoencoder(release.configuration)
        try NFKMLXTripoSGPipeline.loadAutoencoder(into: vae, from: release.component("vae"), dtype: .float32)
        let floors = try record("IK_PARITY_TRIPOSG_FLOOR")
        let latents = try array(reference, Seam.latentsFinal)
        let (projected, features) = vae.decoderFeatures(latents)
        try assertWithinTripoSGFloor(Seam.postQuant, projected, floors, reference)
        try assertWithinTripoSGFloor(Seam.features, features, floors, reference)
        let points = try array(reference, Seam.probePoints).reshaped([1, -1, 3])
        // The embedding's floor is the float32 rounding of its sines and cosines: the reference is within 0.77 steps
        // of the float64 result everywhere. It is held in steps: every element within 2, and 0.5 by root mean square.
        let embedded = NFKTripoSGFrequencyEmbedding.embed(points, frequencies: release.configuration.frequencies)[0]
        XCTAssertEqual(embedded.shape, try array(reference, Seam.probeEmbedding).shape)
        XCTAssertEqual(maximumDifference(embedded[0..., 0 ..< 3], points[0]), 0)
        assertWithinFloat32Steps(Seam.probeEmbedding, embedded, exact: try NFKMLXTripoSGFloors.exact(floors, Seam.probeEmbedding),
                                 largest: 2, rootMeanSquare: 0.5)
        let logits = vae.logits(points, cache: vae.cache(latents))
        try assertWithinTripoSGFloor(Seam.probeLogits, logits.reshaped([-1, 1]), floors, reference)
    }

    func testScribblesConditionsAndCallsMatchTheRecord() throws {
        let reference = try record("IK_PARITY_TRIPOSG_SCRIBBLE")
        let pipeline = try pipeline("IK_VAL_TRIPOSG_SCRIBBLE")
        guard let textEncoder = pipeline.textEncoder else {
            return XCTFail("the scribble pipeline holds a text encoder")
        }
        let floors = try record("IK_PARITY_TRIPOSG_SCRIBBLE_FLOOR")
        let tokens = try array(reference, "tokens").asArray(Int32.self).map(Int.init)
        let text = try pipeline.staging.with(textEncoder) { $0.encode(tokens).hidden }
        try assertWithinTripoSGFloor("clip.last_hidden_state", text, floors, reference)
        let image = try pipeline.imageCondition(pixels: try array(reference, Seam.dinoPixels).transposed(0, 2, 3, 1))
        try assertWithinTripoSGFloor("cond_image", image, floors, reference)
        // The calls read the conditions and confidences the record holds, the inputs of the floor's calls.
        let confidences = (try array(reference, "confidence.prompt").item(Float.self), try array(reference, "confidence.scribble").item(Float.self))
        XCTAssertEqual(confidences.0, 1)
        XCTAssertEqual(confidences.1, 0.4, accuracy: 1e-7)
        let conditions = NFKTripoSGConditions(first: try array(reference, "call0.cond"), second: try array(reference, "call0.cond2"),
                                              firstScale: confidences.0, secondScale: confidences.1)
        try pipeline.staging.use(pipeline.transformer) { net in
            for call in Seam.recordedScribbleCalls {
                guard reference[Seam.call(call, "x")] != nil else { continue }
                let out = net.forward(try array(reference, Seam.call(call, "x")), timestep: try array(reference, Seam.call(call, "t")),
                                      conditions: conditions, observe: nil)
                try assertWithinTripoSGFloor(Seam.call(call, "out"), out, floors, reference)
            }
        }
        let sampled = try record("IK_PARITY_TRIPOSG_SCRIBBLE_FLOOR_SAMPLING")
        var seams = [String: MLXArray]()
        let latents = try pipeline.sample(noise: try array(reference, Seam.noise),
                                          condition: NFKMLXTripoSGCondition(image: try array(reference, "call0.cond2"),
                                                                            text: try array(reference, "call0.cond")),
                                          sampling: nil, promptConfidence: confidences.0, scribbleConfidence: confidences.1,
                                          observe: { step, name, value in seams[Seam.call(step, name)] = value }, observeTransformer: nil)
        let chain = try floatChain(sampled, reference)
        reportEveryStep(seams, chain, reference: try array(sampled, Seam.latentsFinal + ".steps32"))
        try assertWithinChain(seams, chain, reference, calls: Seam.recordedScribbleCalls)
        try assertWithinTripoSGFloor(Seam.latentsFinal, latents, sampled, reference)
    }

    func testTheEncoderMatchesTheRecord() throws {
        let reference = try record("IK_PARITY_TRIPOSG_VAE")
        let release = try NFKMLXTripoSGRelease(directoryURL: try envPath("IK_VAL_TRIPOSG"))
        // The embedding leads with the coordinates and the encoder's input ends with the normals.
        let embedded = try array(reference, "vae.x_kv")
        let surface = concatenated([embedded[.ellipsis, 0 ..< 3], embedded[.ellipsis, (embedded.dim(-1) - 3)...]], axis: -1)
        let candidates = try array(reference, "vae.idx_8192").asArray(Int64.self).map(Int.init)
        let xyz = surface[0, MLXArray(candidates.map { Int32($0) })][0..., 0 ..< 3].asArray(Float.self)
        let selected = NFKTripoSGFarthestPoints.sample(xyz, count: 2048)
        XCTAssertEqual(selected, try array(reference, "vae.fps_2048").asArray(Int64.self).map(Int.init))
        let vae = NFKMLXTripoSGAutoencoder(release.configuration, includesEncoder: true)
        try NFKMLXTripoSGPipeline.loadAutoencoder(into: vae, from: release.component("vae"), dtype: .float32)
        let moments = vae.moments(points: surface, queries: selected.map { candidates[$0] })
        let floors = try record("IK_PARITY_TRIPOSG_FLOOR")
        try assertWithinTripoSGFloor("quant", moments, floors, reference)
        let noise = try array(reference, "posterior.eps")
        let latent = NFKMLXTripoSGAutoencoder.sample(moments: moments, noise: noise)
        let exact = NFKMLXTripoSGFloors.posteriorSample(try NFKMLXTripoSGFloors.exact(floors, "quant"), noise: NFKMLXTripoSGFloors.doubles(noise),
                                    channels: moments.dim(-1) / 2)
        assertWithinTripoSGFloor("posterior.sample", latent, recorded: try array(reference, "posterior.sample"), exact: exact)
    }
}
