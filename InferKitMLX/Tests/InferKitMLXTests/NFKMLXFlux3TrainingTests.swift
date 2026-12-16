//
//  NFKMLXFlux3TrainingTests.swift
//  InferKitMLXTests
//
//  The FLUX 3 Image Klein LoRA recipe against diffusers' DreamBooth LoRA trainer at a tiny random base
//  configuration (`run_reference.py flux3_lora`, IK_PARITY_FLUX3_LORA): the sigma table and draws, the
//  prediction and loss of the trainer's step, each adapter's gradient, the saved file, and the file read back
//  through the adapters the backend factories hold. Runs where MLX has a Metal library.
//

import XCTest
import InferKit
import MLX
import MLXNN
import MLXRandom
@testable import InferKitMLX

final class NFKMLXFlux3TrainingTests: XCTestCase {

    private let config = NFKMLXValidationConfig.environment

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func cosine(_ a: MLXArray, _ b: MLXArray) -> Double {
        let x = a.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        let y = b.reshaped([-1]).asType(.float32).asArray(Float.self).map(Double.init)
        var dot = 0.0, nx = 0.0, ny = 0.0
        for i in 0 ..< min(x.count, y.count) {
            dot += x[i] * y[i]; nx += x[i] * x[i]; ny += y[i] * y[i]
        }
        return (nx > 0 && ny > 0) ? dot / (nx.squareRoot() * ny.squareRoot()) : 0
    }

    private var baseGeometry: NFKMLXFlux3Configuration {
        var geometry = NFKMLXFlux3Configuration.tiny
        geometry.flowMap = false
        return geometry
    }

    private func record() throws -> [String: MLXArray] {
        guard let path = config["IK_PARITY_FLUX3_LORA"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_PARITY_FLUX3_LORA (run_reference.py flux3_lora)")
        }
        return try MLX.loadArrays(url: URL(fileURLWithPath: path))
    }

    private func section(_ prefix: String, of record: [String: MLXArray]) -> [(String, MLXArray)] {
        record.compactMap { key, value in key.hasPrefix(prefix) ? (String(key.dropFirst(prefix.count)), value) : nil }
    }

    private func baseNetwork(_ record: [String: MLXArray]) throws -> NFKMLXFlux3TransformerNet {
        let net = NFKMLXFlux3TransformerNet(baseGeometry)
        try NFKMLXWeights.apply(section("w::", of: record), to: net, verifyShapes: true)
        return net
    }

    func testTheTrainerTargetsEveryBlockProjection() {
        XCTAssertTrue(NFKMLXFlux3Trainable.targets("mode_blocks.image.0.attn.to_q"))
        XCTAssertTrue(NFKMLXFlux3Trainable.targets("mode_blocks.image_cond.4.ff.linear_out"))
        XCTAssertTrue(NFKMLXFlux3Trainable.targets("txt_mode_blocks.2.attn.to_out.0"))
        XCTAssertTrue(NFKMLXFlux3Trainable.targets("single_transformer_blocks.27.ff.linear_in"))
        XCTAssertFalse(NFKMLXFlux3Trainable.targets("context_embedder"))
        XCTAssertFalse(NFKMLXFlux3Trainable.targets("early_stream_modulations.image.linear"))
        XCTAssertFalse(NFKMLXFlux3Trainable.targets("proj_out"))
    }

    func testLoRAObjectiveMatchesTheTrainer() throws {
        try requireMLXRuntime()
        let record = try record()
        func value(_ key: String) throws -> MLXArray { try XCTUnwrap(record[key], "the record has no \(key)") }

        XCTAssertEqual(NFKMLXFlux3Objective.sigmaTable(), try value("sampler.table").asArray(Float.self),
                       "the scheduler's table at shift 6.93")
        XCTAssertEqual(NFKMLXFlux3Objective.sigmas(uniform: try value("sampler.u")).asArray(Float.self),
                       try value("sampler.sigma").asArray(Float.self), "64 draws")
        let sigma = NFKMLXFlux3Objective.sigmas(uniform: try value("u"))
        XCTAssertEqual(sigma.asArray(Float.self), try value("sigma").asArray(Float.self))

        let net = NFKMLXFlux3TransformerNet(baseGeometry)
        let adapted = try NFKMLXLoRA.apply(to: net, rank: 2, alpha: 4) { path, _ in NFKMLXFlux3Trainable.targets(path) }
        let adapterWeights = section("lora::", of: record)
        XCTAssertEqual(adapted * 2, adapterWeights.count, "one adapter per targeted projection")
        try NFKMLXWeights.apply(section("w::", of: record) + adapterWeights, to: net, verifyShapes: true)

        let (latents, text, noise) = (try value("latents"), try value("text"), try value("noise"))
        let prediction = net(try value("noisy"), encoderHidden: text, timestep: sigma,
                             imageIds: NFKMLXFlux3TransformerNet.imageIds(height: 2, width: 3),
                             textIds: NFKMLXFlux3TransformerNet.textIds(length: text.dim(1)))
        let predictionCosine = cosine(prediction, try value("prediction"))
        XCTAssertGreaterThan(predictionCosine, 0.999999)
        func loss(_ net: NFKMLXFlux3TransformerNet) -> MLXArray {
            NFKMLXFlux3Objective.loss(net, latents: latents, text: text, sigma: sigma, noise: noise, height: 2, width: 3)
        }
        let ours = loss(net).item(Float.self), theirs = try value("loss").item(Float.self)
        XCTAssertEqual(ours, theirs, accuracy: 1e-5 * theirs)

        var lowest = 1.0
        for recomputes in [false, true] {
            net.recomputesBlocksInBackward = recomputes
            let gradients = valueAndGrad(model: net) { net, _ in [loss(net)] }(net, []).1.flattened()
            XCTAssertEqual(gradients.count, adapterWeights.count)
            for (key, gradient) in gradients {
                // The reference leaves the reference-mode blocks' adapters, which this batch never reaches,
                // without a gradient.
                guard let expected = record["grad::\(key)"] else {
                    XCTAssertTrue(key.hasPrefix("mode_blocks.image_cond."), key)
                    XCTAssertEqual(abs(gradient).max().item(Float.self), 0, key)
                    continue
                }
                let similarity = cosine(gradient, expected)
                lowest = min(lowest, similarity)
                XCTAssertGreaterThan(similarity, 0.99999, "\(key), recomputed \(recomputes)")
            }
        }
        net.recomputesBlocksInBackward = false

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("flux3-lora-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("pytorch_lora_weights.safetensors")
        try NFKMLXFlux3.saveAdapters(of: net, to: url)
        let (saved, metadata) = try MLX.loadArraysAndMetadata(url: url)
        let trainerFile = record.filter { $0.key.hasPrefix("file::") }
        XCTAssertEqual(Set(saved.keys), Set(trainerFile.keys.map { String($0.dropFirst("file::".count)) }),
                       "the trainer's keys")
        for (key, array) in saved {
            let gap = abs(array - trainerFile["file::\(key)"]!).max().item(Float.self)
            XCTAssertLessThan(gap, 1e-7, key)
        }
        let trainerMetadata = try XCTUnwrap(record["file_metadata::lora_adapter_metadata"])
        let theirsConfiguration = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(trainerMetadata.asArray(UInt8.self))) as? [String: Any])
        let oursConfiguration = try XCTUnwrap(JSONSerialization.jsonObject(
            with: Data(try XCTUnwrap(metadata["lora_adapter_metadata"]).utf8)) as? [String: Any])
        for key in ["transformer.r", "transformer.lora_alpha"] {
            XCTAssertEqual((oursConfiguration[key] as? NSNumber)?.doubleValue,
                           (theirsConfiguration[key] as? NSNumber)?.doubleValue, key)
        }

        let fresh = try baseNetwork(record)
        let strengths = try NFKMLXDiTAdapters.hold([(url: url, strength: 1)], in: fresh)
        let noisy = try value("noisy")
        let reloaded = NFKMLXAdapterRun.$strengths.withValue(strengths) {
            fresh(noisy, encoderHidden: text, timestep: sigma,
                  imageIds: NFKMLXFlux3TransformerNet.imageIds(height: 2, width: 3),
                  textIds: NFKMLXFlux3TransformerNet.textIds(length: text.dim(1)))
        }
        let reloadedCosine = cosine(reloaded, try value("adapted"))
        XCTAssertGreaterThan(reloadedCosine, 0.999999)
        print("VALIDATION PARITY flux3-lora: prediction cosine \(predictionCosine), loss \(ours) vs \(theirs), "
              + "lowest gradient cosine \(lowest), reloaded-file cosine \(reloadedCosine)")
    }

    /// The recipe runs end to end at the tiny configuration: Gaussian adapters with a zero up projection, finite
    /// losses, adapters that move, and a saved file that reloads to the trained prediction.
    func testTheRecipeTrainsSavesAndReloads() throws {
        try requireMLXRuntime()
        MLXRandom.seed(5)
        let net = NFKMLXFlux3TransformerNet(baseGeometry)
        eval(net)
        let original = net.parameters().flattened()
        let example = NFKMLXFlux3TrainingExample(latents: MLXRandom.normal([6, 8]), text: MLXRandom.normal([5, 24]),
                                                 height: 2, width: 3)
        let losses = try NFKMLXFlux3.fineTune(net, examples: { _ in [example, example] }, steps: 3, seed: 7)
        XCTAssertEqual(losses.count, 3)
        XCTAssertTrue(losses.allSatisfy(\.isFinite))
        let adapters = net.leafModules().flattened().compactMap { $0.1 as? NFKMLXLoRAAdapter }
        XCTAssertEqual(adapters.count, 6 * 8, "six projections in each of the eight blocks")
        XCTAssertGreaterThan(adapters.map { abs($0.loraB).max().item(Float.self) }.max() ?? 0, 0, "the up projections trained")
        let frozen = Dictionary(uniqueKeysWithValues: original)
        for (key, value) in net.parameters().flattened() where !key.contains("lora_") {
            XCTAssertEqual(abs(value - frozen[key]!).max().item(Float.self), 0, "\(key) stays frozen")
        }

        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("flux3-recipe-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("adapter.safetensors")
        try NFKMLXFlux3.saveAdapters(of: net, to: url)
        let fresh = NFKMLXFlux3TransformerNet(baseGeometry)
        try NFKMLXWeights.apply(original.filter { !$0.0.contains("lora_") }, to: fresh)
        let strengths = try NFKMLXDiTAdapters.hold([(url: url, strength: 1)], in: fresh)
        func predict(_ net: NFKMLXFlux3TransformerNet) -> MLXArray {
            net(example.latents.expandedDimensions(axis: 0), encoderHidden: example.text.expandedDimensions(axis: 0),
                timestep: MLXArray([Float(0.5)]), imageIds: NFKMLXFlux3TransformerNet.imageIds(height: 2, width: 3),
                textIds: NFKMLXFlux3TransformerNet.textIds(length: 5))
        }
        let reloaded = NFKMLXAdapterRun.$strengths.withValue(strengths) { predict(fresh) }
        XCTAssertGreaterThan(cosine(reloaded, predict(net)), 0.999999)
    }

    func testTheDistilledReleaseTakesNoRecipe() throws {
        try requireMLXRuntime()
        let distilled = NFKMLXFlux3TransformerNet(.tiny)
        XCTAssertThrowsError(try NFKMLXFlux3.fineTune(distilled, examples: { _ in [] }, steps: 1))
    }

    /// Three steps of the reference recipe on the released base transformer (5.55B), over a 512-pixel and a
    /// 1024-pixel image's latent grid and 160 caption tokens, on the bfloat16 base and a 4-bit one, with each
    /// build's memory, each step's peak, and each step's time printed.
    /// One adapted layer at the transformer's widths, its weight packed to 4 bits or held at bfloat16, through a
    /// backward pass to its adapter and input at a 512- and a 1024-pixel step's token count: the packed layer's
    /// pass peaks below the bfloat16 one's at both.
    func testAPackedAdaptedLayersBackwardPeaksBelowTheBFloat16Ones() throws {
        try requireMLXRuntime()
        defer { NFKMLXGPU.clearCache() }
        func gigabytes(_ bytes: Int) -> String { String(format: "%.3f", Double(bytes) / 1e9) }
        for (inputs, outputs) in [(3072, 3072), (3072, 18432), (9216, 3072)] {
            let weight = (MLXRandom.normal([outputs, inputs], key: MLXRandom.key(3)) * 0.02).asType(.bfloat16)
            let (words, scales, biases) = quantized(weight, groupSize: 64, bits: 4, mode: .affine)
            let down = (MLXRandom.normal([inputs, 4], key: MLXRandom.key(4)) * 0.02).asType(.bfloat16)
            let up = (MLXRandom.normal([4, outputs], key: MLXRandom.key(5)) * 0.02).asType(.bfloat16)
            eval(weight, words, scales, biases ?? weight, down, up)
            for tokens in [1184, 4256] {
                let x = MLXRandom.normal([tokens, inputs], key: MLXRandom.key(6)).asType(.bfloat16)
                eval(x)
                var peaks = [String: Int]()
                for packed in [false, true] {
                    let pass = grad { (arrays: [MLXArray]) -> MLXArray in
                        let (x, a, b) = (arrays[0], arrays[1], arrays[2])
                        let base = packed
                            ? quantizedMM(x, words, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4)
                            : matmul(x, weight.transposed())
                        return (base + matmul(matmul(x, a), b)).asType(.float32).square().sum()
                    }
                    NFKMLXGPU.clearCache()
                    NFKMLXGPU.resetPeakMemory()
                    let before = NFKMLXGPU.activeMemory
                    let gradients = pass([x, down, up])
                    eval(gradients)
                    peaks[packed ? "packed" : "bfloat16"] = NFKMLXGPU.peakMemory - before
                }
                print("MEMORY flux3-qlora-layer \(inputs)→\(outputs) \(tokens) tokens: backward peak above the held "
                      + "arrays bfloat16 \(gigabytes(peaks["bfloat16"]!)) GB, 4-bit \(gigabytes(peaks["packed"]!)) GB")
                XCTAssertLessThanOrEqual(peaks["packed"]!, peaks["bfloat16"]!,
                                         "\(inputs)→\(outputs) at \(tokens) tokens")
            }
        }
    }

    func testFlux3LoRAStepsOnReleasedWeights() throws {
        try requireMLXRuntime()
        guard let path = config["IK_VAL_FLUX3_KLEIN_BASE_ROOT"], FileManager.default.fileExists(atPath: path) else {
            throw XCTSkip("set IK_VAL_FLUX3_KLEIN_BASE_ROOT to the base release's directory")
        }
        defer { NFKMLXGPU.clearCache() }
        func gigabytes(_ bytes: Int) -> String { String(format: "%.2f", Double(bytes) / 1e9) }
        var bfloat16Peaks = [Int: Int]()
        for (bits, sides) in [(nil, [32, 64]), (4, [32, 64])] as [(Int?, [Int])] {
            let label = bits.map { "flux3-qlora-\($0)bit" } ?? "flux3-lora-bfloat16"
            NFKMLXGPU.clearCache()
            NFKMLXGPU.resetPeakMemory()
            let buildStart = Date()
            let net = try NFKMLXFlux3.network(directoryURL: URL(fileURLWithPath: path), quantizationBits: bits)
            print("MEMORY \(label) build: \(String(format: "%.1f", Date().timeIntervalSince(buildStart))) s, active "
                  + "\(gigabytes(NFKMLXGPU.activeMemory)) GB, peak \(gigabytes(NFKMLXGPU.peakMemory)) GB")
            fflush(stdout)
            for side in sides {
                let example = NFKMLXFlux3TrainingExample(
                    latents: MLXRandom.normal([side * side, 128], key: MLXRandom.key(1)).asType(.bfloat16),
                    text: MLXRandom.normal([160, 20480], key: MLXRandom.key(2)).asType(.bfloat16),
                    height: side, width: side)
                NFKMLXGPU.resetPeakMemory()
                var stepStart = Date()
                var stepSeconds = [Double](), stepPeaks = [Int]()
                let losses = try NFKMLXFlux3.fineTune(net, examples: { _ in [example] }, steps: 3, seed: 1) { _ in
                    stepSeconds.append(Date().timeIntervalSince(stepStart))
                    stepPeaks.append(NFKMLXGPU.peakMemory)
                    print("MEMORY \(label) \(side * 16)px step \(stepPeaks.count): "
                          + "\(String(format: "%.1f", stepSeconds.last!)) s, peak \(gigabytes(stepPeaks.last!)) GB")
                    fflush(stdout)
                    NFKMLXGPU.resetPeakMemory()
                    stepStart = Date()
                    return true
                }
                print("MEMORY \(label) \(side * 16)px steps: losses \(losses), seconds "
                      + "\(stepSeconds.map { String(format: "%.1f", $0) }), peak \(gigabytes(stepPeaks.max() ?? 0)) GB, "
                      + "trainable \(NFKMLXLoRA.trainableParameterCount(of: net)) parameters")
                fflush(stdout)
                XCTAssertEqual(losses.count, 3)
                XCTAssertTrue(losses.allSatisfy(\.isFinite))
                let peak = stepPeaks.max() ?? 0
                guard let bitsValue = bits else {
                    bfloat16Peaks[side] = peak
                    continue
                }
                // A packed base holds a quarter of the weights, so its step peaks below the bfloat16 step's; a
                // step above it stops before the larger grid, which would swap the machine.
                guard peak < bfloat16Peaks[side] ?? .max else {
                    XCTFail("the \(bitsValue)-bit step at \(side * 16)px peaks at \(gigabytes(peak)) GB, above the "
                            + "bfloat16 step's \(gigabytes(bfloat16Peaks[side] ?? 0)) GB")
                    return
                }
            }
            XCTAssertGreaterThan(NFKMLXLoRA.trainableParameterCount(of: net), 0)
        }
    }
}
