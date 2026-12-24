//
//  NFKMLXCanaryChunkingTests.swift
//  InferKitMLXTests
//
//  How Canary reads a recording longer than its window, against NeMo's `EncDecMultiTaskModel.transcribe`:
//  the chunk plan and the merge of the chunks' token ids. The expected values come from NeMo's own
//  `_find_optimal_chunk_size`, `_chunk_waveform`, and `lcs_alignment_merge_buffer` (nemo-toolkit 2.x,
//  `parallel_chunking`, subsampling 8) run on random overlapping transcripts.
//

import XCTest
import InferKit
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXCanaryChunkingTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    // Each case is `[chunks, merged]` as NeMo's merge answered it.
    private static let mergeCases = """
    [
    [[[4,6,1,1,1,4,3,6],[3,6,0,0,4,7,4,5,3],[5,3,0,6,4]],[4,6,1,1,1,4,3,6,0,0,4,7,4,5,3,0,6,4]],
    [[[7,4,1,0,0,4,2,5,5,7,4,4,1,6,2,5,7,1,0,7,6,7],[6,5,4,5,1,6,2,6,6,6,6],[6,6]],[7,4,1,0,0,4,2,5,5,7,4,4,1,6,2,5,7,1,0,7,6,7,6,5,4,5,1,6,2,6,6,6,6]],
    [[[0,2,2,0,3,0,1,1,0,3,0,3,1,1],[3,1,0,0,1,1,1]],[0,2,2,0,3,0,1,1,0,3,0,3,1,0,0,1,1,1]],
    [[[0,2,1,3,1,0,2,1,0,2,3,3,2,0,0,0,0,0,0,3,2,2,1,3,0,2,2,3,3,1],[1,2,1,3]],[0,2,1,3,1,0,2,1,0,2,3,3,2,0,0,0,0,0,0,3,2,2,1,3,0,2,2,3,3,1,1,2,1,3]],
    [[[3,1,2,3,1,2,2,0,0,1,2,1,0,0,3,2,0,0,0,0,0,2,0,1,0,3,2,3,1,0,2,2,3,3,1,3,0,3,2],[3,2,0,3,1,0,1,2]],[3,1,2,3,1,2,2,0,0,1,2,1,0,0,3,2,0,0,0,0,0,2,0,1,0,3,2,3,1,0,2,2,3,3,1,3,0,3,2,0,3,1,0,1,2]],
    [[[1,1,1,2,0,0,3,2,3,1,1,3,2,3,0,1,2,1,3,0,0,0,0,1,3,3,0,2,2,3,3,0,1,3,2,0,1,1],[3,2,0,1,1,0,1,2,3,1,2,3,2,3,2,2,3,1,2],[1,2,0,1,0,2,3,2]],[1,1,1,2,0,0,3,2,3,1,1,3,2,3,0,1,2,1,3,0,0,0,0,1,3,3,0,2,2,3,3,0,1,3,2,0,1,1,0,1,2,3,1,2,3,2,3,2,2,3,1,2,0,1,0,2,3,2]],
    [[[28,21,3,26,39,32,36,26,2,8,19,29,27,2,23,6,28,7,35,37,15,33,19,25,31,17,29,22,17,27,29,33,8,2,34,10,33,34],[8,2,34,10,33,34,33,22,24,32,38]],[28,21,3,26,39,32,36,26,2,8,19,29,27,2,23,6,28,7,35,37,15,33,19,25,31,17,29,22,17,27,29,33,8,2,34,10,33,34,33,22,24,32,38]],
    [[[7,1,5,0,3,6,1,2,3],[3,6,2,7,6,3,5,6,0,7,6,0,1,7,4,6,7],[6,7,5,3,5,2,1,4]],[7,1,5,0,3,6,1,2,3,3,6,2,7,6,3,5,6,0,7,6,0,1,7,4,6,7,5,3,5,2,1,4]],
    [[[4,1,3,1,5,6,6,3,1,4,7,5,7,5,3,5,3,4,2,7,1,6,6,1,2,1,6,3,1,1,7,5,1,2,3,7,2,5],[5,6,0,3,5,0,5,0],[5,0,7,0,1,4,2,4,3]],[4,1,3,1,5,6,6,3,1,4,7,5,7,5,3,5,3,4,2,7,1,6,6,1,2,1,6,3,1,1,7,5,1,2,3,7,2,5,5,6,0,3,5,0,5,0,7,0,1,4,2,4,3]],
    [[[1,1,2,1,3,2,3,1,3],[1,2,3,1,3,0,1,2,0,1,0,2,2,3,3,2,3,2,3,2,1,1,3],[1,3,0,3,2,0,0,0,2]],[1,1,2,1,3,2,3,1,3,0,1,2,0,1,0,2,2,3,3,2,3,2,3,2,1,1,3,0,3,2,0,0,0,2]],
    [[[7],[5,7,3,1,7,3,1,5]],[7,3,1,5]],
    [[[0,6,0,3,2,5,3],[7,4],[2,1,7,5,1,3,4,5,1,1,7]],[0,6,0,3,2,5,3,7,4,5,1,1,7]],
    [[[7,4,0,6,0,6,1,5,7,0,3,1,4,2,6,0,3,4,0,0],[0,0,1,7,2,7,5,4,2,4,3,3,7,2,1,1,7],[1,7,5]],[7,4,0,6,0,6,1,5,7,0,3,1,4,2,6,0,3,4,0,0,1,7,2,7,5,4,2,4,3,3,7,2,1,1,7,5]],
    [[[0,0,3,0,1,3,1,2,1,3,2,0,2,1,1,0,3,0,3,1,0,2,3,1,1,2,2,1,0,3,0,1],[3,1,0,3,2,3,1,1,1,3,1],[3,1,1,2,0,3]],[0,0,3,0,1,3,1,2,1,3,2,0,2,1,1,0,3,0,3,1,0,2,3,1,1,1,1,3,1,1,2,0,3]],
    [[[0,0,0,3],[5,0,3,1,3,5,5,0,2,4,1,3,0,2]],[0,0,0,3,1,3,5,5,0,2,4,1,3,0,2]],
    [[[1,3,2,3,0,1,3,0,1,3,0,1,3,0],[0,1,3,0,2,2,1,2,2,1,0,3,3],[3,3,0,0]],[1,3,2,3,0,1,3,0,1,3,0,1,3,0,2,2,1,2,2,1,0,3,3,0,0]],
    [[[1,2,1,3,0,2,2,3,3,3,0,0,3,3,1,1,3,3,1,0,2,3,0,2,3,1,0],[0,1],[3,2,2,2,1,0,3,0]],[1,2,1,3,0,2,2,3,3,3,0]],
    [[[4,0,5,3,2],[2,7,0,3,5,1,5,7]],[4,0,5,3,2,7,0,3,5,1,5,7]],
    [[[2,1,2,1,1,1,1,0,0,0,2,0,1,3,2,1,3,1,2,0,2,0,3,0,2,1,2],[0,0,2,1,2,1,3,2,2,2,3,1,1,3,3,1,0,0,0,1,1]],[2,1,2,1,1,1,1,0,0,0,2,0,1,3,2,1,3,1,2,0,2,0,3,0,2,1,2,1,3,2,2,2,3,1,1,3,3,1,0,0,0,1,1]],
    [[[35,32,7,5,23,27,0,0,16,31,10,12,30,8,19],[30,8,19,9,25,0,18,1,24],[1,24,14,21,4,8,3,5,18,2,18]],[35,32,7,5,23,27,0,0,16,31,10,12,30,8,19,9,25,0,18,1,24,14,21,4,8,3,5,18,2,18]],
    [[[34,1,15,8,23,1,34],[1,34,19,31,4,15,13,32,0,38,16],[38,16,7,32]],[34,1,15,8,23,1,34,19,31,4,15,13,32,0,38,16,7,32]],
    [[[35,17,23,33,33,17,8,16,0,35,30,6,23,9,14,25,5,1,39,8,7,3,34,32,13,35,11,16,38],[16,38,11,10,33,1]],[35,17,23,33,33,17,8,16,0,35,30,6,23,9,14,25,5,1,39,8,7,3,34,32,13,35,11,16,38,11,10,33,1]],
    [[[12,33,21,16,22,2,23,19,3,15,11,30,25,12,21,21,8,37,17,14,27,4,14,16,21,35,1,15,36,17,3,32,28,24,12],[],[26]],[12,33,21,16,22,2,23,19,3,15,11,30,25,12,21,21,8,37,17,14,27,4,14,16,21,35,1,15,36,17,3,32,28,24,12,26]],
    [[[21,39,28,16,19,10,24,23,14,5,29,37,6,7,13,33,16,2,19],[13,33,16,2,19,31,31,35,26,30,1,33,22,18,2,29,1,31,25,0,20,22,12],[22,12,15,10,5,25,1]],[21,39,28,16,19,10,24,23,14,5,29,37,6,7,13,33,16,2,19,31,31,35,26,30,1,33,22,18,2,29,1,31,25,0,20,22,12,15,10,5,25,1]],
    [[[4,4,1,5,0,7,3,2],[3,2,7,3,0,3,5,0,7,2,6,2,4,0,2,2,0,2,4,2,5],[2,5,6]],[4,4,1,5,0,7,3,2,7,3,0,3,5,0,7,2,6,2,4,0,2,2,0,2,4,2,5,6]],
    [[[23,29,10,27,1,8,12,23,18,39,17,39,20,27,8],[9,20,27,8,9,35,31,17,12,7,17,27,36,37,18,36,17,2,4,13,9,35]],[23,29,10,27,1,8,12,23,18,39,17,39,20,27,8,9,35,31,17,12,7,17,27,36,37,18,36,17,2,4,13,9,35]],
    [[[],[3,5,7,6,1,4,0,5,4,3,6,0,6,7,2],[7,2,0,4,0,2,5,0,3,0,2,4]],[3,5,7,6,1,4,0,5,4,3,6,0,6,7,2,0,4,0,2,5,0,3,0,2,4]],
    [[[13,10,25,23,15,15,34,13,13,11,33,13,15,34,9,13,15,14,26],[22,9,15,30,17,27,26]],[13,10,25,23,15,15,34,13,13,11,33,13,15,34,9,13,15,14,26]],
    [[[3,7,3,1,1,6,1,7,2,1,1,7,6,2,3,7,1,2,5,0,6,3,0,5,0,0,3,7,4,1,2],[4,1,2,3,1]],[3,7,3,1,1,6,1,7,2,1,1,7,6,2,3,7,1,2,5,0,6,3,0,5,0,0,3,7,4,1,2,3,1]],
    [[[7,12,25,5,6,37,0,3,24,26,2,26,2,16,23,28,24,16,19,7,24,34,22,0,1,23,17,33,28,26,37,24,2,38,1,4,14,1],[20,9,4,3,34,34,25]],[7,12,25,5,6,37,0,3,24,26,2,26,2,16,23,28,24,16,19,7,24,34,22,0,1,23,17,33,28,26,37,24,2,38,1,4,14,1,20,9,4,3,34,34,25]],
    [[[1,1,1,2,0,3,0,3,0,3,3],[2,3,1,0,1,3,1,3,1,0,0,2,3,1,3,3,2,3,1]],[1,1,1,2,0,3,0,3,0,3,3,1,3,1,0,0,2,3,1,3,3,2,3,1]],
    [[[6,6],[5,6,6,5,3,2,7,7,0,7,7,0,3,2,2,7,7]],[6,6,5,3,2,7,7,0,7,7,0,3,2,2,7,7]],
    [[[1,0,2,0,3,3,0,1,2,3,3,0,3,1,2,3,1,3,2,2,2],[3,3,2,2,2,3,0]],[1,0,2,0,3,3,0,1,2,3,3,0,3,1,2,3,1,3,2,2,2,3,0]],
    [[[4,8,38,3,18,23,27,7,20,35,18,6,24,35,7,28,1,25],[24,24,35,7,28,1,25,12,6,25,4,19]],[4,8,38,3,18,23,27,7,20,35,18,6,24,35,7,28,1,25,12,6,25,4,19]],
    [[[8,37,5,2,25,35,25,34,36,3,25,19,6,0,2,12,30,38,3],[0,2,12,30,38,3,34,39,24,39,9,38,5,13,2,29,11,6,11,2,26,6],[26,6,8,19,35,16,19]],[8,37,5,2,25,35,25,34,36,3,25,19,6,0,2,12,30,38,3,34,39,24,39,9,38,5,13,2,29,11,6,11,2,26,6,8,19,35,16,19]],
    [[[2,3,0,0,1,0,3,2,3,1,1,3,3,3,3,2,0,1,2,2,2,0,2,1,0,2,2,3,1,2,1,1,3,1,0,0,2,0],[1,0,0,2,0,0,0,2,0,2,3,0,0,0,1,1,3,2],[3,2,1,1,3,0,1,1,0,0]],[2,3,0,0,1,0,3,2,3,1,1,3,3,3,3,2,0,1,2,2,2,0,2,1,0,2,2,3,1,2,1,1,3,1,0,0,2,0,0,0,2,0,2,3,0,0,0,1,1,3,2,1,1,3,0,1,1,0,0]],
    [[[],[7,15,23,32,33,22,31,2]],[7,15,23,32,33,22,31,2]],
    [[[4],[6,4,0,4,6,5,3,1,3,3,2]],[4,6,5,3,1,3,3,2]],
    [[[10,18,6,27,29,27,27,12],[14,6,27,29,27,27,12,9,26,11]],[10,18,6,27,29,27,27,12,9,26,11]],
    [[[],[1,3,2,1,0,3,1,0,2,2,3,2,0,3]],[1,3,2,1,0,3,1,0,2,2,3,2,0,3]]
    ]
    """

    func testChunkSizesMatchTheReference() {
        let expected = [639_999: 639_999, 640_000: 480_000, 640_001: 480_000, 976_000: 512_000,
                        1_600_000: 560_000, 2_192_123: 576_000, 9_600_000: 496_000, 57_600_000: 592_000]
        for (total, size) in expected {
            XCTAssertEqual(NFKMLXCanaryChunking.chunkSize(totalSamples: total, sampleRate: 16000), size, "\(total) samples")
        }
    }

    func testARecordingOfFortySecondsOrMoreIsReadInOverlappingChunks() {
        func plan(_ total: Int) -> [[Int]] {
            NFKMLXCanaryChunking.chunks(totalSamples: total, sampleRate: 16000).map { [$0.lowerBound, $0.upperBound] }
        }
        XCTAssertEqual(plan(639_999), [[0, 639_999]])
        XCTAssertEqual(plan(720_000), [[0, 480_000], [464_000, 720_000]])
        XCTAssertEqual(plan(1_600_000), [[0, 560_000], [544_000, 1_104_000], [1_088_000, 1_600_000]])
        XCTAssertEqual(plan(2_192_123), [[0, 576_000], [560_000, 1_136_000], [1_120_000, 1_696_000], [1_680_000, 2_192_123]])
    }

    func testARecordingOverAnHourIsReadInHours() {
        let hour = 3600 * 16000
        XCTAssertEqual(NFKMLXCanaryChunking.windows(totalSamples: hour, sampleRate: 16000), [0 ..< hour])
        XCTAssertEqual(NFKMLXCanaryChunking.windows(totalSamples: 2 * hour + 5, sampleRate: 16000),
                       [0 ..< hour, hour ..< 2 * hour, 2 * hour ..< 2 * hour + 5])
    }

    func testChunkTranscriptsMergeAsTheReferenceMergesThem() throws {
        let cases = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(Self.mergeCases.utf8)) as? [[Any]])
        XCTAssertEqual(cases.count, 40)
        for (index, item) in cases.enumerated() {
            let chunks = try XCTUnwrap(item[0] as? [[Int]])
            let merged = try XCTUnwrap(item[1] as? [Int])
            XCTAssertEqual(NFKMLXCanaryChunking.merged(chunks, subsamplingFactor: 8), merged, "case \(index): \(chunks)")
        }
    }

    func testALongRecordingDecodesEachChunkAndMergesTheirIds() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        // The chunk plan counts seconds at the model's rate, so at 400 samples a second its 30 to 40 second
        // chunks are a few thousand samples. One encoder and one decoder layer read them.
        var configuration = NFKMLXCanaryConfiguration.tiny
        configuration.sampleRate = 400
        configuration.maxDecodeTokens = 4
        configuration.encoderLayers = 1
        configuration.decoderLayers = 1
        let net = NFKMLXCanaryNet(configuration)
        eval(net.parameters())
        let rate = net.configuration.sampleRate
        let recording = (0 ..< 45 * rate).map { Float(sin(Double($0) * 0.031) * 0.3 + sin(Double($0) * 0.0007) * 0.2) }
        let prompt = [7, 4, 9, 10]

        let chunks = NFKMLXCanaryChunking.chunks(totalSamples: recording.count, sampleRate: rate)
        XCTAssertEqual(chunks.count, 2)
        let hypotheses = chunks.map { net.recognize(Array(recording[$0]), prompt: prompt) }
        let expected = NFKMLXCanaryChunking.merged(hypotheses, subsamplingFactor: net.configuration.subsamplingFactor)
        XCTAssertEqual(net.recognizeRecording(recording, prompt: prompt), [expected])

        let short = Array(recording.prefix(5 * rate))
        XCTAssertEqual(net.recognizeRecording(short, prompt: prompt), [net.recognize(short, prompt: prompt)])
    }

    // No id ends a hypothesis, so each of the recording's two chunks writes its limit of four tokens.
    func testACancelledJobEndsARecordingAtItsToken() throws {
        try requireMLXRuntime()
        MLXRandom.seed(11)
        var configuration = NFKMLXCanaryConfiguration.tiny
        configuration.sampleRate = 400
        configuration.maxDecodeTokens = 4
        configuration.encoderLayers = 1
        configuration.decoderLayers = 1
        configuration.eos = -1
        let net = NFKMLXCanaryNet(configuration)
        eval(net.parameters())
        let recording = (0 ..< 45 * 400).map { (index: Int) -> Float in sinf(Float(index) * 0.031) * 0.3 }
        for (limit, expected) in [(Int.max, 8), (2, 2), (5, 5)] {
            let job = NFKInferenceJob()
            let reports = NFKMLXReportCounter()
            job.progressHandler = { job in
                if reports.increment() == limit { job.cancel() }
            }
            let ids = NFKMLXRunScope.running(job) { net.recognizeRecording(recording, prompt: [7, 4, 9, 10]) }
            XCTAssertEqual(reports.value, expected)
            XCTAssertEqual(job.progress, 0.99 * Double(expected) / 8, accuracy: 1e-9)
            XCTAssertEqual(ids == [[]], limit != Int.max, "a cancelled recording merges no partial chunk")
        }
    }
}
