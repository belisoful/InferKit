//
//  NFKMLXErrorScopeCoverageTests.swift
//  InferKitMLXTests
//
//  Every run of every backend computes inside NFKMLXErrorScope, read from the package's sources: an MLX
//  error outside the scope ends the process, and no test can run one for each of the backends.
//

import XCTest

final class NFKMLXErrorScopeCoverageTests: XCTestCase {

    private static let sourceDirectory: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("Sources/InferKitMLX")

    private static let runSignature = "func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {"

    /// How a synchronous run starts when another method holds its scope: a lifecycle's `withState`, the
    /// backend's own job, or the backend it stands for.
    private static let delegatedRuns: [String] = [
        "try lifecycle.withState {", "let job = submitInferenceJob(for: request)", "try loaded().runInference(for: request)",
    ]

    /// What a background task or queue block that finishes a job itself must contain: the scope, a
    /// lifecycle's `withState`, a synchronous run that enters the scope, or the diffusion run, which enters it.
    private static let scopedJobForms: [String] = [
        "NFKMLXErrorScope.run", "withState", ".runInference(for: request)", "NFKMLXDiffusionBackend.run(",
    ]

    /// How a job's background work opens: a detached task, or a block on a dispatch queue.
    private static let backgroundOpeners: [String] = ["Task.detached(priority: .userInitiated) {", ".async {"]

    private func sources() throws -> [(name: String, text: String)] {
        let urls: [URL] = try FileManager.default.contentsOfDirectory(at: Self.sourceDirectory,
                                                                      includingPropertiesForKeys: nil)
        return try urls.filter { $0.pathExtension == "swift" }.sorted { $0.path < $1.path }.map { url in
            (url.lastPathComponent, try String(contentsOf: url, encoding: .utf8))
        }
    }

    func testEverySynchronousRunEntersTheErrorScope() throws {
        var runs = 0
        for (name, text) in try sources() {
            let lines: [String] = text.components(separatedBy: "\n")
            for (index, line) in lines.enumerated() where line.hasSuffix(Self.runSignature) {
                runs += 1
                let next: String = lines[(index + 1)...].first { !$0.trimmingCharacters(in: .whitespaces).isEmpty } ?? ""
                let statement: String = next.trimmingCharacters(in: .whitespaces)
                let scoped: Bool = statement.hasPrefix("try NFKMLXErrorScope.run {")
                    || Self.delegatedRuns.contains { statement.hasPrefix($0) }
                XCTAssertTrue(scoped, "\(name):\(index + 1) computes outside NFKMLXErrorScope: \(statement)")
            }
        }
        XCTAssertGreaterThanOrEqual(runs, 90, "the scan reads every backend's run")
    }

    func testEveryBackgroundTaskThatFinishesAJobComputesInTheErrorScope() throws {
        var tasks = 0
        for (name, text) in try sources() {
            for opener in Self.backgroundOpeners {
                var search: String.Index = text.startIndex
                while let start = text.range(of: opener, range: search ..< text.endIndex) {
                    let body: Substring = Self.block(in: text, after: start.upperBound)
                    search = start.upperBound
                    guard body.contains(".finish(with") else {
                        continue
                    }
                    tasks += 1
                    let scoped: Bool = Self.scopedJobForms.contains { body.contains($0) }
                    let line: Int = text[..<start.lowerBound].reduce(1) { $1 == "\n" ? $0 + 1 : $0 }
                    XCTAssertTrue(scoped, "\(name):\(line) finishes a job from background work outside "
                                  + "NFKMLXErrorScope; submit through NFKMLXRunScope.submit")
                }
            }
        }
        XCTAssertGreaterThanOrEqual(tasks, 10, "the scan reads the job forms")
    }

    /// The text from `start`, which follows an opening brace, up to the brace that closes it.
    private static func block(in text: String, after start: String.Index) -> Substring {
        var depth = 1
        var index: String.Index = start
        while index < text.endIndex {
            let character: Character = text[index]
            if character == "{" {
                depth += 1
            } else if character == "}" {
                depth -= 1
                if depth == 0 {
                    break
                }
            }
            index = text.index(after: index)
        }
        return text[start ..< index]
    }
}
