//
//  NFKMLXStableFast3DInputTests.swift
//  InferKitMLXTests
//
//  The parameters Stable Fast 3D takes and refuses. No network runs.
//

import XCTest
import InferKit
@testable import InferKitMLX

final class NFKMLXStableFast3DInputTests: XCTestCase {

    private func options(_ parameters: [String: Any]) throws -> NFKMLXStableFast3DOptions {
        try NFKMLXStableFast3DBackend.options(from: NFKInferenceRequest(inputs: [:], parameters: parameters))
    }

    func testAForegroundRatioOutsideItsRangeAndAnUnreadableValueAreRefused() throws {
        XCTAssertEqual(try options([NFKMLXStableFast3DParameterKey.foregroundRatio: 0.05]).foregroundRatio, 0.05)
        XCTAssertEqual(try options([NFKParameterSeed: 9]).seed, 9)
        let refused: [(String, Any)] = [
            (NFKMLXStableFast3DParameterKey.foregroundRatio, 0.0), (NFKMLXStableFast3DParameterKey.foregroundRatio, 1.01),
            (NFKMLXStableFast3DParameterKey.foregroundRatio, Double.nan), (NFKMLXStableFast3DParameterKey.foregroundRatio, "0.85"),
            (NFKMLXStableFast3DParameterKey.textureResolution, "1024"),
        ]
        for (key, value) in refused {
            XCTAssertThrowsError(try options([key: value]), "\(key) at \(value)") { error in
                XCTAssertTrue(error.localizedDescription.contains(key), error.localizedDescription)
            }
        }
        XCTAssertThrowsError(try options([NFKMLXStableFast3DParameterKey.textureFormat: 3]))
    }

    func testAFramedSquareOfGigabytesIsRefused() throws {
        // One opaque row 600 pixels wide, whose square at 0.05 is 11,980 pixels a side.
        var rgba = [UInt8](repeating: 0, count: 600 * 4 * 4)
        for x in 0 ..< 600 { rgba[(600 + x) * 4 + 3] = 255 }
        func verify(_ ratio: Double) throws {
            try NFKMLXStableFast3D.verifyFraming(rgba: rgba, width: 600, height: 4, foregroundRatio: ratio)
        }
        XCTAssertThrowsError(try verify(0.05)) { error in
            XCTAssertTrue(error.localizedDescription.contains(NFKMLXStableFast3DParameterKey.foregroundRatio), error.localizedDescription)
        }
        XCTAssertNoThrow(try verify(0.1))
        XCTAssertNoThrow(try verify(0.85))
        let opaque = [UInt8](repeating: 255, count: 600 * 4 * 4)
        XCTAssertNoThrow(try NFKMLXStableFast3D.verifyFraming(rgba: opaque, width: 600, height: 4, foregroundRatio: 0.05),
                         "an opaque image is not framed")
    }
}
