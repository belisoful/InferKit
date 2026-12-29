//
//  NFKMLXCatalogReconstructionTests.swift
//  InferKitMLXTests
//
//  The 3D descriptors against the backends they describe: the same inputs, outputs, and request options.
//

import XCTest
import InferKit
import MLX
@testable import InferKitMLX

final class NFKMLXCatalogReconstructionTests: XCTestCase {

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private static let descriptors: [NFKModelDescriptor] = NFKMLXModelDescriptors.modelDescriptors()

    private func descriptor(_ name: String) throws -> NFKModelDescriptor {
        try XCTUnwrap(Self.descriptors.first { $0.registryName == name }, name)
    }

    /// Holds the descriptor of `name` to what `backend` declares: its request options, since a backend declares
    /// nothing it reads at load. A backend declares the adapters' strengths only while it holds adapters, and
    /// the descriptor lists them for every load.
    private func assertDescribed(_ backend: any NFKInferenceBackend, _ name: String) throws {
        let descriptor = try descriptor(name)
        let options = Set(descriptor.requestOptions.map(\.key)).subtracting([NFKParameterAdapterStrengths])
        XCTAssertEqual(Set(descriptor.inputs.map(\.key)), backend.supportedInputKeys ?? [], name)
        XCTAssertEqual(Set(descriptor.outputs.map(\.key)), backend.supportedOutputKeys ?? [], name)
        XCTAssertEqual(options, backend.supportedParameterKeys ?? [], name)
    }

    // The networks keep their released geometry: nothing evaluates a parameter, so none is allocated.

    func testTheReconstructorsListWhatTheirBackendsDeclare() throws {
        try assertDescribed(NFKMLXTripoSRBackend(net: NFKMLXTripoSRNet(NFKMLXTripoSRConfiguration()), identifier: "unloaded"),
                            NFKMLXTripoSR.modelName)

        let grid = NFKMLXTetrahedralGrid.lattice(divisions: 1)
        let fast = NFKMLXStableFast3DBackend(net: NFKMLXStableFast3D.makeNet(NFKMLXStableFast3DConfiguration()), grid: grid,
                                             weightsURL: nil, identifier: "unloaded")
        try assertDescribed(fast, NFKMLXStableFast3D.modelName)

        struct Unbuilt: Error {}
        let points = NFKMLXSPAR3DModel(configuration: .released, grid: grid, resident: true,
                                       pointDiffusion: { throw Unbuilt() }, reconstruction: { throw Unbuilt() },
                                       estimators: { throw Unbuilt() })
        try assertDescribed(NFKMLXSPAR3DBackend(model: points, identifier: "unloaded"), NFKMLXSPAR3D.modelName)
    }

    func testTheGeneratorsListWhatTheirBackendsDeclare() throws {
        let trellis = NFKMLXTrellisPipeline.random(configuration: NFKMLXTrellisConfiguration())
        try assertDescribed(NFKMLXTrellisBackend(pipeline: trellis, identifier: "unloaded"),
                            NFKMLXTrellisFactory.specification(.imageLarge).name)
        struct Unbuilt: Error {}
        let hi3dgen = NFKMLXHi3DGenPipeline(trellis: trellis, normals: NFKTrellisStage(keepsResident: true) { throw Unbuilt() },
                                            birefnet: NFKTrellisStage(keepsResident: true) { throw Unbuilt() })
        try assertDescribed(NFKMLXHi3DGenBackend(pipeline: hi3dgen), NFKMLXHi3DGenFactory.modelName)
        for variant in [NFKMLXTripoSGVariant.base, .scribble] {
            let pipeline = NFKMLXTripoSGPipeline(randomAt: NFKMLXTripoSGConfiguration(), variant: variant,
                                                 dinov2: NFKMLXDinov2Configuration())
            try assertDescribed(NFKMLXTripoSGBackend(pipeline: pipeline, identifier: "unloaded"),
                                NFKMLXTripoSGFactory.specification(variant).name)
        }
    }

    func testAnOutputARequestTurnsOffIsNotRequired() throws {
        for variant in [NFKMLXTrellisVariant.imageLarge, .textBase, .textLarge, .textXLarge] {
            let name = NFKMLXTrellisFactory.specification(variant).name
            let described = try descriptor(name)
            XCTAssertEqual(described.outputs.filter(\.isRequired).map(\.key), [], name)
            XCTAssertTrue(described.options.contains { $0.key == NFKMLXTrellisParameterKey.outputs }, name)
        }
    }
}
