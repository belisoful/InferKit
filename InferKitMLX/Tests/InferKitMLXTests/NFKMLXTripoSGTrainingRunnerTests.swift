//
//  NFKMLXTripoSGTrainingRunnerTests.swift
//  InferKitMLXTests
//
//  TripoSG's and MIDI-3D's LoRA recipes under the training engine: tiny networks stopped and resumed over
//  pictures and meshes, and one step on each release.
//

import CoreGraphics
import InferKit
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import InferKitMLX

final class NFKMLXTripoSGTrainingRunnerTests: XCTestCase {
    private var directory: URL!

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func setUpWithError() throws {
        directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: directory)
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
    }

    // MARK: Networks

    private static func configuration(scene: Bool) -> NFKMLXTripoSGConfiguration {
        var configuration = NFKMLXTripoSGConfiguration()
        configuration.width = 32
        configuration.heads = 4
        configuration.layers = 5
        configuration.latentChannels = 8
        configuration.conditionWidth = scene ? 12 : 16
        configuration.secondConditionWidth = scene ? 16 : nil
        configuration.multiInstanceBlocks = scene ? [1, 2] : []
        configuration.frequencies = 3
        configuration.autoencoderHeads = 2
        configuration.encoderWidth = 16
        configuration.encoderLayers = 1
        configuration.decoderWidth = 16
        configuration.decoderLayers = 2
        configuration.tokens = 6
        return configuration
    }

    /// Every parameter of `module` drawn from `seed`, so each call builds the same network.
    private static func randomized<Net: Module>(_ module: Net, seed: UInt64) -> Net {
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: module.parameters().flattened().count)
        let drawn = module.parameters().flattened().sorted { $0.0 < $1.0 }.enumerated().map { index, entry in
            (entry.0, MLXRandom.uniform(low: Float(-0.3), high: Float(0.3), entry.1.shape, key: keys[index]))
        }
        module.update(parameters: ModuleParameters.unflattened(drawn))
        eval(module)
        return module
    }

    private static func imageEncoder(patch: Int, side: Int, channels: Int) -> NFKMLXDinov2Configuration {
        var configuration = NFKMLXDinov2Configuration()
        configuration.width = 16
        configuration.depth = 1
        configuration.heads = 2
        configuration.patchSize = patch
        configuration.imageSize = side
        configuration.channels = channels
        return configuration
    }

    private static func transformer(scene: Bool) -> NFKMLXTripoSGTransformer {
        randomized(NFKMLXTripoSGTransformer(configuration(scene: scene)), seed: 11)
    }

    private static func surfaceEncoder(scene: Bool) -> NFKMLXTripoSGSurfaceEncoder {
        randomized(NFKMLXTripoSGTraining.surfaceEncoder(configuration: configuration(scene: scene)), seed: 12)
    }

    private let objects = NFKMLXTrainingEngine(runners: [NFKMLXTripoSGTrainingRunner(variant: .base, checksRelease: false, reader: { _, _ in
        let pipeline = NFKMLXTripoSGPipeline(randomAt: configuration(scene: false), variant: .base,
                                             dinov2: imageEncoder(patch: 112, side: 224, channels: 3))
        try pipeline.staging.use(pipeline.dinov2) { _ = randomized($0, seed: 13) }
        return .init(pipeline: pipeline, encoder: surfaceEncoder(scene: false))
    }, network: { _, _ in transformer(scene: false) })])

    private let scenes = NFKMLXTrainingEngine(runners: [NFKMLXMIDI3DTrainingRunner(checksRelease: false, reader: { _ in
        let clip = NFKMLXMIDI3DImageEncoderConfiguration(
            tower: NFKMLXWanAnimateImageEncoderConfiguration(hiddenSize: 16, layers: 1, heads: 2, intermediateSize: 32, imageSize: 224,
                                                             patchSize: 56, layerNormEps: 1e-5, quickGELU: true),
            projectionWidth: 12)
        let pipeline = NFKMLXMIDI3DPipeline(randomAt: configuration(scene: true), imageEncoder: clip,
                                            dinov2: imageEncoder(patch: 128, side: 512, channels: 7))
        try pipeline.staging.use(pipeline.imageEncoder) { _ = randomized($0, seed: 14) }
        try pipeline.staging.use(pipeline.dinov2) { _ = randomized($0, seed: 15) }
        return .init(pipeline: pipeline, encoder: surfaceEncoder(scene: true))
    }, network: { _, _ in transformer(scene: true) })])

    // MARK: Items

    /// A colored block on transparency, or on white where `opaque`.
    private func picture(opaque: Bool = false) throws -> CGImage {
        var rgba = [UInt8](repeating: opaque ? 255 : 0, count: 64 * 64 * 4)
        for y in 16 ..< 48 {
            for x in 12 ..< 52 {
                let start = 4 * (64 * y + x)
                rgba.replaceSubrange(start ..< start + 4, with: [180, 120, 60, 255])
            }
        }
        return try NFKMLXImageBridge.cgImage(rgba: rgba, width: 64, height: 64, options: NFKMLXImageOptions())
    }

    /// A gray map whose left and right halves are the scene's two objects.
    private func segmentation() throws -> CGImage {
        let bytes = (0 ..< 64 * 64).map { index -> UInt8 in index % 64 < 32 ? 80 : 160 }
        let provider = try XCTUnwrap(CGDataProvider(data: Data(bytes) as CFData))
        return try XCTUnwrap(CGImage(width: 64, height: 64, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: 64,
                                     space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: 0),
                                     provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
    }

    private func box(_ width: Float, at x: Float = 0) throws -> NFKMesh {
        var positions = [Float]()
        for corner in 0 ..< 8 {
            positions += [x + (corner & 1 == 0 ? -width : width), corner & 2 == 0 ? -0.3 : 0.3, corner & 4 == 0 ? -0.4 : 0.4]
        }
        let indices: [UInt32] = [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5,
                                 3, 7, 5]
        return try NFKMesh(positions: positions.withUnsafeBufferPointer { Data(buffer: $0) }, normals: nil, colors: nil,
                           textureCoordinates: nil, indices: indices.withUnsafeBufferPointer { Data(buffer: $0) })
    }

    private func object(_ width: Float, opaque: Bool = false) throws -> NFKTrainingItem {
        NFKTrainingItem(inputs: [NFKInputImage: try picture(opaque: opaque)], outputs: [NFKOutputMesh: try box(width)])
    }

    private func scene(_ width: Float, objects: Int = 2) throws -> NFKTrainingItem {
        let meshes = try (0 ..< objects).map { try box(width, at: $0 == 0 ? -0.5 : 0.5) }
        return NFKTrainingItem(inputs: [NFKInputImage: try picture(opaque: true), NFKInputMask: try segmentation()],
                               outputs: [NFKOutputMeshes: meshes])
    }

    private func request(_ recipe: String, output: String, items: [NFKTrainingItem], model: URL? = nil) -> NFKTrainingRequest {
        let request = NFKTrainingRequest(recipeIdentifier: recipe, modelURL: model ?? directory, items: NFKTrainingItemList(items: items),
                                         outputURL: directory.appendingPathComponent(output))
        request.settings = [NFKTrainingSettingSteps: 4, NFKTrainingSettingRank: 2, NFKTrainingSettingLearningRate: 1e-2,
                            NFKTrainingSettingSeed: 3, NFKMLXTrainingSettingKey.surfacePoints: 64]
        return request
    }

    @discardableResult
    private func finish(_ job: NFKTrainingJob, within seconds: TimeInterval = 240) -> NFKTrainingJob {
        let ended = expectation(description: "ended")
        job.completionHandler = { _ in ended.fulfill() }
        wait(for: [ended], timeout: seconds)
        return job
    }

    private func weights(_ url: URL) throws -> [String: [Float]] {
        try loadArrays(url: url).mapValues { $0.asArray(Float.self) }
    }

    // MARK: The recipes

    func testTheRecipesReadWhatTheirModelsReadAndWrite() throws {
        for name in ["triposg", "triposg-scribble", "midi-3d"] {
            let recipe = try XCTUnwrap(NFKMLXTrainingEngine.shared.recipe(withIdentifier: "\(name)/lora"))
            let descriptor = try XCTUnwrap(NFKModelCatalog.shared.descriptor(withIdentifier: name))
            XCTAssertEqual(recipe.inputPorts.map(\.key), descriptor.inputs.map(\.key), name)
            XCTAssertTrue(Set(recipe.outputPorts.map(\.key)).isSubset(of: descriptor.outputs.map(\.key)), name)
            XCTAssertTrue(descriptor.adapterBases.contains(try XCTUnwrap(recipe.adapterBase)), name)
            XCTAssertTrue(recipe.canExtendSteps, name)
        }
    }

    func testTheMemoryIsStatedForWhatWasRecordedAlone() throws {
        func estimate(_ name: String, _ settings: [String: Any]) -> (bytes: Int?, basis: String) {
            let request = request("\(name)/lora", output: "out.safetensors", items: [])
            request.settings = settings
            let estimate = NFKMLXTrainingEngine.shared.memoryEstimate(for: request)
            return (estimate.peakByteCount?.intValue, estimate.basis)
        }
        XCTAssertEqual(estimate("triposg", [:]).bytes, 8_120_000_000)
        XCTAssertEqual(estimate("triposg", [:]).basis, NFKTrainingMemoryBasisMeasured)
        XCTAssertEqual(estimate("triposg", [NFKTrainingSettingRank: 4]).basis, NFKTrainingMemoryBasisApproximate)
        let others: [[String: Any]] = [[NFKTrainingSettingRank: 32], [NFKTrainingSettingBaseBits: 8],
                                       [NFKMLXTrainingSettingKey.halfPrecision: true],
                                       [NFKMLXTrainingSettingKey.recomputesBlocks: false],
                                       [NFKMLXTrainingSettingKey.adaptsFeedForward: true]]
        for settings in others {
            XCTAssertNil(estimate("triposg", settings).bytes)
        }
        XCTAssertNil(estimate("triposg-scribble", [:]).bytes)

        let objects = NFKMLXTrainingSettingKey.objectsPerStep
        XCTAssertEqual(estimate("midi-3d", [objects: 2]).bytes, 10_720_000_000)
        XCTAssertEqual(estimate("midi-3d", [objects: 2]).basis, NFKTrainingMemoryBasisMeasured)
        XCTAssertEqual(estimate("midi-3d", [objects: 1]).basis, NFKTrainingMemoryBasisApproximate)
        XCTAssertEqual(estimate("midi-3d", [objects: 3]).bytes, 12_590_000_000)
        XCTAssertEqual(estimate("midi-3d", [objects: 3]).basis, NFKTrainingMemoryBasisApproximate)
        XCTAssertEqual(estimate("midi-3d", [objects: 4]).basis, NFKTrainingMemoryBasisMeasured)
        XCTAssertNil(estimate("midi-3d", [objects: 5]).bytes)
        XCTAssertNil(estimate("midi-3d", [:]).bytes, "the scenes decide")
    }

    func testAFolderThatIsNotTheReleaseIsAProblem() throws {
        for name in ["triposg/lora", "triposg-scribble/lora", "midi-3d/lora"] {
            let problems = NFKMLXTrainingEngine.shared.problems(with: request(name, output: "out.safetensors", items: [try object(0.5)]))
            XCTAssertTrue(problems.contains { $0.key == "modelURL" && $0.code == NFKTrainingProblemMissingModel }, name)
        }
    }

    // MARK: Runs

    private func assertAResumedRunEqualsAWholeOne(_ engine: NFKMLXTrainingEngine, _ recipe: String, items: [NFKTrainingItem],
                                                  base: String) throws {
        let whole = request(recipe, output: "whole.safetensors", items: items)
        whole.checkpointDirectoryURL = directory.appendingPathComponent("checkpoints")
        whole.checkpointInterval = 2
        let wholeJob = finish(try engine.startTraining(whole))
        XCTAssertNil(wholeJob.error)

        let rest = request(recipe, output: "rest.safetensors", items: items)
        rest.resumeCheckpointURL = try XCTUnwrap(wholeJob.checkpoints.first).directoryURL
        let resumed = finish(try engine.startTraining(rest))
        XCTAssertNil(resumed.error)
        XCTAssertEqual(resumed.stepReports.map(\.loss), wholeJob.stepReports.suffix(2).map(\.loss))
        let written = try weights(whole.outputURL)
        XCTAssertEqual(try weights(rest.outputURL), written)
        XCTAssertTrue(written.contains { $0.key.hasSuffix("lora_B.weight") && $0.value.contains { $0 != 0 } })
        let report = try NFKModelCatalog().inspectAdapter(at: whole.outputURL, forModelIdentifier: nil)
        XCTAssertEqual(report.rank, 2)
        XCTAssertEqual(report.baseModelName, base)
    }

    func testAStoppedAndResumedObjectRunEqualsAnUninterruptedOne() throws {
        try requireMLXRuntime()
        try assertAResumedRunEqualsAWholeOne(objects, "triposg/lora", items: [try object(0.5), try object(0.2), try object(0.8)],
                                             base: "VAST-AI/TripoSG")
    }

    func testAStoppedAndResumedSceneRunEqualsAnUninterruptedOne() throws {
        try requireMLXRuntime()
        try assertAResumedRunEqualsAWholeOne(scenes, "midi-3d/lora", items: [try scene(0.3), try scene(0.1)], base: "VAST-AI/MIDI-3D")
    }

    func testAnItemTheEncodersCannotReadEndsTheRunByItsIndex() throws {
        try requireMLXRuntime()
        let runs = [(objects, request("triposg/lora", output: "a.safetensors", items: [try object(0.5), try object(0.5, opaque: true)])),
                    (scenes, request("midi-3d/lora", output: "b.safetensors", items: [try scene(0.3), try scene(0.3, objects: 1)]))]
        for (engine, request) in runs {
            let error = try XCTUnwrap(finish(try engine.startTraining(request)).error) as NSError
            XCTAssertEqual(error.code, NFKTrainingError.unusableItem.rawValue)
            XCTAssertEqual((error.userInfo[NFKTrainingProblemsKey] as? [NFKTrainingProblem])?.first?.itemIndex, 1)
        }
    }

    // MARK: The releases

    private func assertTheReleaseTrains(_ recipe: String, key: String, item: NFKTrainingItem,
                                         settings: [String: Any] = [:]) throws -> URL {
        guard let path = NFKMLXValidationConfig.environment[key] else { throw XCTSkip("set \(key) to the release directory") }
        let release = URL(fileURLWithPath: path)
        let request = request(recipe, output: "adapters.safetensors", items: [item], model: release)
        request.settings = settings.merging([NFKTrainingSettingSteps: NFKMLXTrainingMemoryProbe.steps(or: 2)]) { $1 }
        NFKMLXGPU.resetPeakMemory()
        let job = finish(try NFKMLXTrainingEngine.shared.startTraining(request), within: 1800)
        XCTAssertNil(job.error)
        XCTAssertTrue(job.stepReports.allSatisfy { $0.loss.isFinite })
        NFKMLXTrainingMemoryProbe.printPeaks(of: "\(recipe) \(settings)", job)
        return release
    }

    func testTheObjectReleaseTrainsAndHoldsTheAdapters() throws {
        try requireMLXRuntime()
        let release = try assertTheReleaseTrains("triposg/lora", key: "IK_VAL_TRIPOSG", item: try object(0.5))
        XCTAssertNoThrow(try NFKMLXTripoSGFactory.backend(
            variant: .base, directoryURL: release, birefnetWeightsURL: nil, residency: .staged,
            adapterURLs: [directory.appendingPathComponent("adapters.safetensors")], strengths: [1]))
    }

    func testTheSceneReleaseTrainsAndHoldsTheAdapters() throws {
        try requireMLXRuntime()
        // A step's memory grows with its objects; the scene holds two.
        let objects = ProcessInfo.processInfo.environment["IK_MIDI3D_MEMORY_OBJECTS"].flatMap { Int($0) }
        let release = try assertTheReleaseTrains(
            "midi-3d/lora", key: "IK_VAL_MIDI3D", item: try scene(0.3),
            settings: objects.map { [NFKMLXTrainingSettingKey.objectsPerStep: $0] } ?? [:])
        XCTAssertNoThrow(try NFKMLXMIDI3DFactory.backend(
            directoryURL: release, residency: .staged,
            adapterURLs: [directory.appendingPathComponent("adapters.safetensors")], strengths: [1]))
    }
}
