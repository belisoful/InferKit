//
//  NFKMLXFloat32AttentionOrderTests.swift
//  InferKitMLXTests
//
//  MLX's fused float32 GPU attention (`MLXFast.scaledDotProductAttention`, the steel attention kernel) against
//  MLX Python's at the shapes MIDI's image towers attend. The kernel's exponential is `fast::exp2` and its
//  Metal library here is built with fast math, where MLX Python's is built without; a record of MLX Python's
//  outputs on seeded inputs (IK_MLX_SDPA_RECORD, from `mlx_sdpa_record.py`) shows whether the reference oracle
//  can take MLX Python's kernel as the port's. Runs with IK_MLX_PRODUCT_ORDER=1, reports each shape's
//  differing elements, and asserts none.
//

import XCTest
import MLX
import MLXFast
@testable import InferKitMLX

final class NFKMLXFloat32AttentionOrderTests: XCTestCase {

    override func setUpWithError() throws {
        try super.setUpWithError()
        try XCTSkipUnless(NFKMLXValidationConfig.environment["IK_MLX_PRODUCT_ORDER"] == "1",
                          "set IK_MLX_PRODUCT_ORDER=1")
    }

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil, "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    func testTheFusedAttentionMatchesMLXPython() throws {
        try requireMLXRuntime()
        guard let path = NFKMLXValidationConfig.environment["IK_MLX_SDPA_RECORD"] else {
            throw XCTSkip("set IK_MLX_SDPA_RECORD")
        }
        let record = try loadArrays(url: URL(fileURLWithPath: path))
        for name in ["dino", "clip"] {
            let queries = try XCTUnwrap(record["\(name).queries"])
            let keys = try XCTUnwrap(record["\(name).keys"])
            let values = try XCTUnwrap(record["\(name).values"])
            let expected = try XCTUnwrap(record["\(name).output"])
            let output = MLXFast.scaledDotProductAttention(queries: queries, keys: keys, values: values,
                                                          scale: 0.125, mask: nil)
            let ours = output.asArray(Float.self)
            let theirs = expected.asArray(Float.self)
            let differing = zip(ours, theirs).filter { $0.bitPattern != $1.bitPattern }.count
            let largest = zip(ours, theirs).map { abs($0 - $1) }.max() ?? 0
            print("MLX attention \(name): \(differing) of \(ours.count) differ from MLX Python, largest \(largest)")
            XCTAssertEqual(ours.count, theirs.count, name)
            XCTAssertEqual(differing, 0, "\(name): the reference oracle's MLX attention rerun takes MLX Python's kernel")
        }
    }
}
