//
//  NFKMLXPaddedConvolutionTests.swift
//  InferKitMLXTests
//
//  MLX pads a convolution's channels to a multiple of 16 with a scalar zero. mlx core 0.32.2 frees that
//  zero before the GPU reads it, so a scalar made meanwhile can take its buffer and become the padding
//  (ml-explore/mlx#4660, in core 0.32.4 and later). Every input here is ones, so each right answer is a
//  small integer that float32 holds exactly, and padding with anything but zero raises it.
//

import XCTest
import Foundation
import MLX
@testable import InferKitMLX

final class NFKMLXPaddedConvolutionTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    override func tearDown() {
        if NFKMLXGPU.metalLibraryURL != nil {
            NFKMLXGPU.clearCache()
        }
        super.tearDown()
    }

    /// Makes nonzero scalars on its own thread until it is stopped, the way a second model in one process
    /// does. Each one takes a small buffer from MLX's cache.
    private final class ScalarMaker: @unchecked Sendable {
        private let lock = NSLock()
        private let finished = DispatchSemaphore(value: 0)
        private var stopped = false

        private var isStopped: Bool { lock.withLock { stopped } }

        func start() {
            Thread.detachNewThread {
                var held: [MLXArray] = []
                var index = 0
                while !self.isStopped {
                    let scalar = MLXArray(Float(index % 7 + 1))
                    if held.count < 64 {
                        held.append(scalar)
                    } else {
                        held[index % 64] = scalar
                    }
                    index += 1
                }
                withExtendedLifetime(held) {}
                self.finished.signal()
            }
        }

        func stop() {
            lock.withLock { stopped = true }
            finished.wait()
        }
    }

    /// Evaluates `convolution` 20 times behind queued GPU work while another thread makes scalars, and
    /// returns the largest value of every round that is not `expected`. The queued work holds the
    /// convolution back after MLX has encoded it, which is when a freed zero can be taken.
    private func wrongMaxima(expected: Float, _ convolution: (_ gate: MLXArray) -> MLXArray) -> [Float] {
        let limit = NFKMLXGPU.cacheLimit
        NFKMLXGPU.setCacheLimit(512 << 20)
        let maker = ScalarMaker()
        maker.start()
        defer {
            maker.stop()
            NFKMLXGPU.synchronize()
            NFKMLXGPU.setCacheLimit(limit)
        }
        var wrong: [Float] = []
        for _ in 0 ..< 20 {
            var queued = MLXArray.ones([2048, 2048])
            for _ in 0 ..< 6 {
                queued = matmul(queued, queued) * Float(1.0 / 2048)
            }
            let output = convolution(queued.sum() * 0)
            asyncEval(output)
            let largest = output.max().item(Float.self)
            if largest != expected {
                wrong.append(largest)
            }
        }
        return wrong
    }

    private func plane(channels: Int, gate: MLXArray) -> MLXArray {
        conv2d(MLXArray.ones([1, 64, 64, channels]) + gate, MLXArray.ones([32, 7, 7, channels]))
    }

    func testAPlaneWhoseChannelsArePaddedReadsZeros() throws {
        try requireMLXRuntime()
        let wrong = wrongMaxima(expected: 49 * 8) { plane(channels: 8, gate: $0) }
        XCTAssertEqual(wrong, [], "8 channels are padded to 16")
    }

    func testAVolumeWhoseChannelsArePaddedReadsZeros() throws {
        try requireMLXRuntime()
        let wrong = wrongMaxima(expected: 8 * 3) { gate in
            conv3d(MLXArray.ones([1, 4, 32, 32, 3]) + gate, MLXArray.ones([4, 2, 2, 2, 3]))
        }
        XCTAssertEqual(wrong, [], "3 channels are padded to 16")
    }

    /// The gradient with respect to the input runs the convolution with its channels swapped, so a
    /// convolution to 8 channels pads on the way back and not on the way forward.
    func testAnInputGradientWhoseChannelsArePaddedReadsZeros() throws {
        try requireMLXRuntime()
        let kernel = MLXArray.ones([8, 3, 3, 16])
        let gradient = grad { (x: MLXArray) in conv2d(x, kernel).sum() }
        let wrong = wrongMaxima(expected: 9 * 8) { gate in gradient(MLXArray.ones([1, 64, 64, 16]) + gate) }
        XCTAssertEqual(wrong, [], "8 channels are padded to 16")
    }

    /// The control: 16 channels are never padded, so the same work reads right on any core.
    func testAPlaneThatNeedsNoPaddingIsRight() throws {
        try requireMLXRuntime()
        XCTAssertEqual(wrongMaxima(expected: 49 * 16) { plane(channels: 16, gate: $0) }, [])
    }
}
