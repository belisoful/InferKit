//
//  NFKMLXWeightsTests.swift
//  InferKitMLXTests
//
//  The checkpoint key-coverage guard. MLX's `update(parameters:)` ignores unrecognized keys, so a
//  checkpoint whose names do not match leaves parameters randomly initialized and the model produces
//  garbage without any error — the U²-Net failure. These verify the guard catches that and stays out of
//  the way of a matching checkpoint.
//

import XCTest
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXWeightsTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    func testAMatchingCheckpointApplies() throws {
        try requireMLXRuntime()
        let source = Linear(4, 4)
        let target = Linear(4, 4)
        let mapped = source.parameters().flattened()
        try NFKMLXWeights.apply(mapped, to: target)
        eval(target)
        XCTAssertEqual(target.weight.asArray(Float.self), source.weight.asArray(Float.self),
                       "the checkpoint's values reached the module")
    }

    func testAMisnamedCheckpointThrowsInsteadOfLoadingRandomWeights() throws {
        try requireMLXRuntime()
        let source = Linear(4, 4)
        // The U²-Net shape of the bug: every key carries a suffix the module does not know, so nothing
        // matches and `update(parameters:)` alone would leave the module at its random initialization.
        let misnamed = source.parameters().flattened().map { ($0.0 + "_s1", $0.1) }

        XCTAssertThrowsError(try NFKMLXWeights.apply(misnamed, to: Linear(4, 4))) { error in
            guard case NFKMLXError.weightsMismatch(let detail) = error else {
                return XCTFail("expected weightsMismatch, got \(error)")
            }
            XCTAssertTrue(detail.contains("weight"), "names the uncovered parameters: \(detail)")
            XCTAssertTrue(detail.contains("remap"), "points at the fix: \(detail)")
        }
    }

    func testAPartiallyCoveredCheckpointThrows() throws {
        try requireMLXRuntime()
        let source = Linear(4, 4)
        let partial = source.parameters().flattened().filter { $0.0 != "bias" }
        XCTAssertThrowsError(try NFKMLXWeights.apply(partial, to: Linear(4, 4)),
                             "a checkpoint missing one parameter is still a silent-corruption risk")
    }

    func testExtraCheckpointKeysAreHarmless() throws {
        try requireMLXRuntime()
        let source = Linear(4, 4)
        // Real checkpoints carry keys the module does not use (`num_batches_tracked`, a teacher branch).
        let extra = source.parameters().flattened() + [("teacher.weight", MLXArray.zeros([4, 4]))]
        XCTAssertNoThrow(try NFKMLXWeights.apply(extra, to: Linear(4, 4)))
    }

    func testStrictFalseAllowsADeliberatePartialLoad() throws {
        try requireMLXRuntime()
        let partial = Linear(4, 4).parameters().flattened().filter { $0.0 != "bias" }
        XCTAssertNoThrow(try NFKMLXWeights.apply(partial, to: Linear(4, 4), strict: false))
    }

    // MARK: - Parts a module is built without

    /// A module whose gate and bias a configuration may leave out, as an optional layer and an optional
    /// parameter.
    private final class OptionalParts: Module {
        @ModuleInfo var gate: Linear?
        @ModuleInfo var body: Linear
        let bias: MLXArray?

        init(gated: Bool) {
            _gate.wrappedValue = gated ? Linear(2, 2) : nil
            _body.wrappedValue = Linear(2, 2)
            bias = gated ? MLXArray.zeros([2]) : nil
            super.init()
        }
    }

    private func assertRefused(_ mapped: [(String, MLXArray)], into module: Module, strict: Bool, naming keys: [String],
                               file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertThrowsError(try NFKMLXWeights.apply(mapped, to: module, strict: strict), file: file, line: line) { error in
            guard case NFKMLXError.weightsMismatch(let detail) = error else {
                return XCTFail("expected weightsMismatch, got \(error)", file: file, line: line)
            }
            for key in keys {
                XCTAssertTrue(detail.contains(key), "names \(key): \(detail)", file: file, line: line)
            }
        }
    }

    func testATensorForAPartTheModuleIsBuiltWithoutThrowsAndLoadsNothing() throws {
        try requireMLXRuntime()
        let full: [(String, MLXArray)] = OptionalParts(gated: true).parameters().flattened()
        for strict in [true, false] {
            let module = OptionalParts(gated: false)
            let before: [Float] = module.body.weight.asArray(Float.self)
            assertRefused(full, into: module, strict: strict, naming: ["gate.weight", "gate.bias", "bias"])
            XCTAssertEqual(module.body.weight.asArray(Float.self), before, "a refused load leaves the module as it was")
        }
        XCTAssertNoThrow(try NFKMLXWeights.apply(full, to: OptionalParts(gated: true)))
        assertRefused(Linear(2, 2).parameters().flattened(), into: Linear(2, 2, bias: false), strict: true, naming: ["bias"])
    }

    func testATensorAtANestingTheModuleDoesNotHaveThrows() throws {
        try requireMLXRuntime()
        let nested: [(String, MLXArray)] = [("weight.scale", MLXArray.zeros([4])), ("bias", MLXArray.zeros([4]))]
        assertRefused(nested, into: Linear(4, 4), strict: false, naming: ["weight.scale"])
    }

    // MARK: - Saving

    private func temporaryURL(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent(name)
    }

    func testASavedCheckpointReportsItsOwnLayoutAndReloadsExactly() throws {
        try requireMLXRuntime()
        let url = temporaryURL("\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        let source = Conv2d(inputChannels: 3, outputChannels: 4, kernelSize: 3)
        try NFKMLXWeights.save(source, to: url)

        let checkpoint = try NFKMLXWeights.loadCheckpoint(url: url)
        XCTAssertFalse(checkpoint.needsConvTranspose,
                       "a checkpoint written by save is already in the module's layout")

        // The layout marker is what lets a model's loadWeights skip its PyTorch transpose, so applying
        // the arrays unchanged must reproduce the source exactly.
        let target = Conv2d(inputChannels: 3, outputChannels: 4, kernelSize: 3)
        try NFKMLXWeights.apply(Array(checkpoint.arrays), to: target)
        XCTAssertEqual(target.weight.asArray(Float.self), source.weight.asArray(Float.self))
        XCTAssertEqual(target.weight.shape, source.weight.shape,
                       "no transpose was applied in either direction")
    }

    func testAConvertedCheckpointStillReportsPyTorchLayout() throws {
        try requireMLXRuntime()
        let url = temporaryURL("\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        // What every Tools/*-to-safetensors converter produces: no InferKit layout metadata.
        try MLX.save(arrays: ["weight": MLXArray.zeros([4, 3, 3, 3])], url: url)

        let checkpoint = try NFKMLXWeights.loadCheckpoint(url: url)
        XCTAssertTrue(checkpoint.needsConvTranspose,
                      "an unmarked checkpoint keeps the existing PyTorch-layout behavior")
    }

    func testAnUnreadableCheckpointSaysItCannotBeRead() throws {
        let url = temporaryURL("\(UUID().uuidString).pth")
        try Data([0x50, 0x4B, 0x03, 0x04]).write(to: url)
        try FileManager.default.setAttributes([.posixPermissions: 0o000], ofItemAtPath: url.path)
        defer {
            try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: url.path)
            try? FileManager.default.removeItem(at: url)
        }
        XCTAssertThrowsError(try NFKMLXWeights.loadCheckpoint(url: url)) { error in
            guard case NFKMLXError.checkpointNotReadable(let detail) = error else {
                return XCTFail("expected checkpointNotReadable, got \(error)")
            }
            XCTAssertTrue(detail.contains(url.lastPathComponent), "the error names the file: \(detail)")
        }
    }

    func testAMissingCheckpointKeepsTheReadersOwnError() throws {
        try requireMLXRuntime()
        let url = temporaryURL("\(UUID().uuidString).safetensors")
        XCTAssertThrowsError(try NFKMLXWeights.loadCheckpoint(url: url)) { error in
            if case NFKMLXError.checkpointNotReadable = error {
                XCTFail("a missing file is not an unreadable one: \(error)")
            }
        }
    }

    func testSavingRejectsAURLThatCannotCarryMetadata() throws {
        try requireMLXRuntime()
        let url = temporaryURL("\(UUID().uuidString).npy")
        XCTAssertThrowsError(try NFKMLXWeights.save(Linear(4, 4), to: url)) { error in
            guard case NFKMLXError.checkpointNotWritable = error else {
                return XCTFail("expected checkpointNotWritable, got \(error)")
            }
        }
    }

    func testSavingOverAnExistingCheckpointReplacesItInPlace() throws {
        try requireMLXRuntime()
        let url = temporaryURL("\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        try NFKMLXWeights.save(Linear(4, 4), to: url)
        let second = Linear(4, 4)
        try NFKMLXWeights.save(second, to: url)

        let checkpoint = try NFKMLXWeights.loadCheckpoint(url: url)
        let reloaded = Linear(4, 4)
        try NFKMLXWeights.apply(Array(checkpoint.arrays), to: reloaded)
        XCTAssertEqual(reloaded.weight.asArray(Float.self), second.weight.asArray(Float.self),
                       "the later write won, and the atomic replacement left no scratch file behind")

        let strays = try FileManager.default.contentsOfDirectory(
            atPath: url.deletingLastPathComponent().path).filter { $0.hasPrefix(".") && $0.hasSuffix(".safetensors") }
        XCTAssertTrue(strays.isEmpty, "no scratch file survived: \(strays)")
    }

    func testSavingIncludesNonTrainableParameters() throws {
        try requireMLXRuntime()
        let url = temporaryURL("\(UUID().uuidString).safetensors")
        defer { try? FileManager.default.removeItem(at: url) }

        // A model carrying batch-normalization running statistics must reload complete, so the file
        // covers every parameter rather than only the trainable ones.
        let source = BatchNorm(featureCount: 4)
        source.freeze()
        try NFKMLXWeights.save(source, to: url)

        let checkpoint = try NFKMLXWeights.loadCheckpoint(url: url)
        XCTAssertNoThrow(try NFKMLXWeights.apply(Array(checkpoint.arrays), to: BatchNorm(featureCount: 4)),
                         "the saved file covers every parameter the module expects")
    }

    // Needs no Metal library: the check reads a location and never touches MLX.
    func testALoadWithoutTheMetalLibraryThrowsAndNamesTheBundle() {
        XCTAssertThrowsError(try NFKMLXGPU.requireMetalLibrary(at: nil)) { error in
            guard case NFKMLXError.metalLibraryNotFound = error else {
                return XCTFail("expected metalLibraryNotFound, got \(error)")
            }
            XCTAssertTrue(error.localizedDescription.contains("mlx-swift_Cmlx.bundle"), error.localizedDescription)
        }
        XCTAssertNoThrow(try NFKMLXGPU.requireMetalLibrary(at: URL(fileURLWithPath: "/default.metallib")))
    }
}
