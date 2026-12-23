//
//  NFKMLXSaveDirectoryTests.swift
//  InferKitMLXTests
//
//  A save writes each file whole beside its destination and renames it into place, into the release itself
//  or beside it, and writes a linked file as the file the link names. Every case runs on folders built here,
//  with no released weights.
//

import XCTest
import MLX
import MLXNN
@testable import InferKitMLX

final class NFKMLXSaveDirectoryTests: XCTestCase {

    private func requireMLXRuntime() throws {
        try XCTSkipIf(NFKMLXGPU.metalLibraryURL == nil,
                      "no Metal library for MLX; run Tools/mlx-metallib.sh or xcodebuild")
    }

    private func scratch() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("save-directory-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    /// A release folder holding `config.json`, `tokenizer.json`, one weight shard, and a subfolder.
    private func release(in root: URL) throws -> URL {
        let release = root.appendingPathComponent("release")
        try FileManager.default.createDirectory(at: release.appendingPathComponent("speech_tokenizer"),
                                                withIntermediateDirectories: true)
        try Data(#"{"model_type":"probe"}"#.utf8).write(to: release.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: release.appendingPathComponent("tokenizer.json"))
        try Data("shard".utf8).write(to: release.appendingPathComponent("model-00001-of-00002.safetensors"))
        try Data("nested".utf8).write(to: release.appendingPathComponent("speech_tokenizer/config.json"))
        return release
    }

    private func listing(_ directory: URL) throws -> [String] {
        try FileManager.default.subpathsOfDirectory(atPath: directory.path).sorted()
    }

    private func assertNotWritable(_ body: @autoclosure () throws -> Void, file: StaticString = #filePath,
                                   line: UInt = #line) {
        XCTAssertThrowsError(try body(), file: file, line: line) { error in
            guard case NFKMLXError.checkpointNotWritable = error else {
                return XCTFail("\(error)", file: file, line: line)
            }
        }
    }

    private func isRegularFile(_ url: URL) throws -> Bool {
        let type = try FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType
        return type == .typeRegular
    }

    func testADirectoryIsPlacedAgainstTheReleaseThroughLinksAndMissingComponents() throws {
        let root = try scratch()
        let release = try release(in: root)
        let manager = FileManager.default
        let link = root.appendingPathComponent("link")
        try manager.createSymbolicLink(at: link, withDestinationURL: release)
        let inner = root.appendingPathComponent("inner")
        try manager.createSymbolicLink(at: inner, withDestinationURL: release.appendingPathComponent("speech_tokenizer"))

        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: release, against: release), .same)
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: link, against: release), .same)
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: release, against: link), .same)
        let dotted = release.appendingPathComponent("speech_tokenizer/..")
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: dotted, against: release), .same)

        let existing = release.appendingPathComponent("speech_tokenizer")
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: existing, against: release), .inside)
        let unmade = release.appendingPathComponent("tuned/voice")
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: unmade, against: release), .inside)
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: link.appendingPathComponent("tuned"), against: release), .inside)
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: inner.appendingPathComponent("tuned"), against: release), .inside)

        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: root.appendingPathComponent("tuned"), against: release), .apart)
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: root.appendingPathComponent("release-tuned"), against: release),
                       .apart)
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: root, against: release), .apart)
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: release, against: root.appendingPathComponent("absent")), .apart)
    }

    func testAReleaseNamedInAnotherCaseIsTheReleaseWhereTheVolumeFoldsCase() throws {
        let root = try scratch()
        let release = try release(in: root)
        let shouted = root.appendingPathComponent("RELEASE")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: shouted.path), "the volume keeps case apart")
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: shouted, against: release), .same)
        XCTAssertEqual(NFKMLXSaveDirectory.placement(of: shouted.appendingPathComponent("tuned"), against: release), .inside)
    }

    func testACopyWritesTheFileALinkNamesAndReplacesADanglingLink() throws {
        let root = try scratch()
        let manager = FileManager.default
        let blobs = root.appendingPathComponent("blobs"), snapshot = root.appendingPathComponent("snapshots/main")
        let saved = root.appendingPathComponent("saved")
        for directory in [blobs, snapshot, saved] {
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        try Data("blob".utf8).write(to: blobs.appendingPathComponent("abc"))
        try manager.createSymbolicLink(atPath: snapshot.appendingPathComponent("config.json").path,
                                       withDestinationPath: "../../blobs/abc")
        let destination = saved.appendingPathComponent("config.json")
        try manager.createSymbolicLink(atPath: destination.path, withDestinationPath: "../nowhere")

        try NFKMLXSaveDirectory.copyFile(at: snapshot.appendingPathComponent("config.json"), to: destination)
        XCTAssertTrue(try isRegularFile(destination))
        XCTAssertEqual(try Data(contentsOf: destination), Data("blob".utf8))

        try Data("newer".utf8).write(to: blobs.appendingPathComponent("abc"))
        try NFKMLXSaveDirectory.copyFile(at: snapshot.appendingPathComponent("config.json"), to: destination)
        XCTAssertEqual(try Data(contentsOf: destination), Data("newer".utf8), "a file already there is replaced")
    }

    func testACopyFromALinkToTheDestinationLeavesTheOnlyCopy() throws {
        let root = try scratch()
        let manager = FileManager.default
        let release = root.appendingPathComponent("release"), saved = root.appendingPathComponent("saved")
        for directory in [release, saved] {
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        let destination = saved.appendingPathComponent("config.json")
        try Data("only".utf8).write(to: destination)
        try manager.createSymbolicLink(atPath: release.appendingPathComponent("config.json").path,
                                       withDestinationPath: "../saved/config.json")

        try NFKMLXSaveDirectory.copyFile(at: release.appendingPathComponent("config.json"), to: destination)
        XCTAssertTrue(try isRegularFile(destination))
        XCTAssertEqual(try Data(contentsOf: destination), Data("only".utf8))

        let kept = release.appendingPathComponent("tokenizer.json"), linked = saved.appendingPathComponent("tokenizer.json")
        try Data("kept".utf8).write(to: kept)
        try manager.createSymbolicLink(atPath: linked.path, withDestinationPath: "../release/tokenizer.json")
        try NFKMLXSaveDirectory.copyFile(at: kept, to: linked)
        XCTAssertTrue(try isRegularFile(linked), "a link to the source becomes the file")
        XCTAssertEqual(try Data(contentsOf: linked), Data("kept".utf8))
        XCTAssertEqual(try Data(contentsOf: kept), Data("kept".utf8))
    }

    func testAReplacementThatFailsPartWayLeavesTheOldFileAndNoScratch() throws {
        let root = try scratch()
        let destination = root.appendingPathComponent("config.json")
        try Data("old".utf8).write(to: destination)
        struct Stopped: Error {}
        var handed: URL?

        XCTAssertThrowsError(try NFKMLXSaveDirectory.replacing(destination) { scratch in
            handed = scratch
            try Data("part".utf8).write(to: scratch)
            throw Stopped()
        })
        XCTAssertEqual(try Data(contentsOf: destination), Data("old".utf8))
        XCTAssertEqual(try listing(root), ["config.json"])
        let scratch = try XCTUnwrap(handed)
        XCTAssertEqual(scratch.deletingLastPathComponent().path, destination.deletingLastPathComponent().path,
                       "the new file is written in the destination's folder, so the rename stays on one volume")
        XCTAssertEqual(scratch.pathExtension, "json")

        try NFKMLXSaveDirectory.replacing(destination) { try Data("new".utf8).write(to: $0) }
        XCTAssertEqual(try Data(contentsOf: destination), Data("new".utf8))
        XCTAssertEqual(try listing(root), ["config.json"])
    }

    func testAReplacementOverALinkLeavesTheFileTheLinkNames() throws {
        let root = try scratch()
        let manager = FileManager.default
        let blobs = root.appendingPathComponent("blobs"), snapshot = root.appendingPathComponent("snapshot")
        for directory in [blobs, snapshot] {
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        try Data("cached".utf8).write(to: blobs.appendingPathComponent("abc"))
        let destination = snapshot.appendingPathComponent("config.json")
        try manager.createSymbolicLink(atPath: destination.path, withDestinationPath: "../blobs/abc")

        try NFKMLXSaveDirectory.replacing(destination) { try Data("saved".utf8).write(to: $0) }
        XCTAssertTrue(try isRegularFile(destination))
        XCTAssertEqual(try Data(contentsOf: destination), Data("saved".utf8))
        XCTAssertEqual(try Data(contentsOf: blobs.appendingPathComponent("abc")), Data("cached".utf8))
    }

    func testAWriteIntoTheReleaseItselfReplacesTheWeightsAndKeepsItsOtherFiles() throws {
        try requireMLXRuntime()
        let root = try scratch()
        let release = try release(in: root)
        let link = root.appendingPathComponent("link")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: release)
        let expected = (try listing(release) + ["model.safetensors"]).sorted()
        let saved = release.appendingPathComponent("model.safetensors")

        for directory in [release, link, release.appendingPathComponent("speech_tokenizer/..")] {
            let net = Linear(2, 2)
            try NFKMLXSaveDirectory.write(net, toDirectoryURL: directory, release: release,
                                          copying: ["config.json", "tokenizer.json"])
            XCTAssertEqual(try listing(release), expected)
            XCTAssertEqual(try NFKMLXWeights.loadCheckpoint(url: saved).arrays["weight"]?.asArray(Float.self),
                           net.weight.asArray(Float.self))

            let second = Linear(2, 2)
            try NFKMLXSa2VA.write(second, toDirectoryURL: directory, release: release)
            XCTAssertEqual(try listing(release), expected)
            XCTAssertEqual(try NFKMLXWeights.loadCheckpoint(url: saved).arrays["weight"]?.asArray(Float.self),
                           second.weight.asArray(Float.self))
        }
        XCTAssertEqual(try Data(contentsOf: release.appendingPathComponent("config.json")),
                       Data(#"{"model_type":"probe"}"#.utf8))
        XCTAssertEqual(try Data(contentsOf: release.appendingPathComponent("tokenizer.json")), Data("{}".utf8))
    }

    func testAnInPlaceSaveIntoACacheSnapshotLeavesTheCachedFiles() throws {
        try requireMLXRuntime()
        let root = try scratch()
        let manager = FileManager.default
        let blobs = root.appendingPathComponent("blobs"), snapshot = root.appendingPathComponent("snapshots/main")
        for directory in [blobs, snapshot] {
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        try Data("cached weights".utf8).write(to: blobs.appendingPathComponent("w"))
        try Data("{}".utf8).write(to: blobs.appendingPathComponent("c"))
        try manager.createSymbolicLink(atPath: snapshot.appendingPathComponent("model.safetensors").path,
                                       withDestinationPath: "../../blobs/w")
        try manager.createSymbolicLink(atPath: snapshot.appendingPathComponent("config.json").path,
                                       withDestinationPath: "../../blobs/c")
        let net = Linear(2, 2)

        try NFKMLXSaveDirectory.write(net, toDirectoryURL: snapshot, release: snapshot, copying: ["config.json"])
        let saved = snapshot.appendingPathComponent("model.safetensors")
        XCTAssertTrue(try isRegularFile(saved), "the link in the snapshot is replaced")
        XCTAssertEqual(try NFKMLXWeights.loadCheckpoint(url: saved).arrays["weight"]?.asArray(Float.self),
                       net.weight.asArray(Float.self))
        XCTAssertEqual(try Data(contentsOf: blobs.appendingPathComponent("w")), Data("cached weights".utf8))
        XCTAssertFalse(try isRegularFile(snapshot.appendingPathComponent("config.json")), "a file left in place stays a link")
        XCTAssertEqual(try listing(snapshot), ["config.json", "model.safetensors"])
    }

    /// A release in numbered parts: an index naming two parts, one of them a link into `blobs`, beside a
    /// weight file the index does not name.
    private func partedRelease(in root: URL) throws -> URL {
        let manager = FileManager.default
        let release = try release(in: root)
        let blobs = root.appendingPathComponent("blobs")
        try manager.createDirectory(at: blobs, withIntermediateDirectories: true)
        try Data("part two".utf8).write(to: blobs.appendingPathComponent("p2"))
        try manager.createSymbolicLink(atPath: release.appendingPathComponent("model-00002-of-00002.safetensors").path,
                                       withDestinationPath: "../blobs/p2")
        try Data("apart".utf8).write(to: release.appendingPathComponent("sam.safetensors"))
        try Data("outside".utf8).write(to: root.appendingPathComponent("outside.safetensors"))
        let weightMap = ["a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors",
                         "c": "../outside.safetensors", "d": "config.json", "e": "model.safetensors"]
        let index = try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
        try index.write(to: release.appendingPathComponent("model.safetensors.index.json"))
        return release
    }

    func testTheReplacedPartsAreTheOnesTheIndexNamesInTheDirectory() throws {
        let root = try scratch()
        let release = try partedRelease(in: root)
        try Data("saved".utf8).write(to: release.appendingPathComponent("model.safetensors"))

        try NFKMLXSaveDirectory.removeReplacedParts(in: release)
        XCTAssertEqual(try listing(release), ["config.json", "model.safetensors", "sam.safetensors", "speech_tokenizer",
                                              "speech_tokenizer/config.json", "tokenizer.json"])
        XCTAssertEqual(try Data(contentsOf: release.appendingPathComponent("model.safetensors")), Data("saved".utf8))
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent("blobs/p2")), Data("part two".utf8),
                       "a linked part loses its link, and the file it names stays")
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent("outside.safetensors")), Data("outside".utf8))

        try NFKMLXSaveDirectory.removeReplacedParts(in: release)
        XCTAssertEqual(try listing(release).count, 6, "a directory with no index is left as it is")
    }

    func testAnInPlaceSaveRemovesTheReleasesPartsAndASaveBesideItLeavesThem() throws {
        try requireMLXRuntime()
        let root = try scratch()
        let release = try partedRelease(in: root)
        let before = try listing(release)
        let beside = root.appendingPathComponent("tuned")

        try NFKMLXSa2VA.write(Linear(2, 2), toDirectoryURL: beside, release: release)
        XCTAssertEqual(try listing(release), before)
        XCTAssertEqual(try listing(beside), ["config.json", "model.safetensors", "tokenizer.json"])

        let net = Linear(2, 2)
        try NFKMLXSa2VA.write(net, toDirectoryURL: release, release: release)
        XCTAssertEqual(try listing(release), ["config.json", "model.safetensors", "sam.safetensors", "speech_tokenizer",
                                              "speech_tokenizer/config.json", "tokenizer.json"])
        let saved = try NFKMLXWeights.loadCheckpoint(url: release.appendingPathComponent("model.safetensors")).arrays
        XCTAssertEqual(saved["weight"]?.asArray(Float.self), net.weight.asArray(Float.self))
        XCTAssertEqual(try NFKMLXReleaseWeights.files(inDirectory: release).map(\.lastPathComponent), ["model.safetensors"])
    }

    func testAnInPlaceSaveOfANetworkStillReadingTheReplacedFileKeepsItsWeights() throws {
        try requireMLXRuntime()
        let root = try scratch()
        let release = try release(in: root)
        let saved = release.appendingPathComponent("model.safetensors")
        let first = Linear(64, 64)
        try NFKMLXWeights.save(first, to: saved)
        let expected = first.weight.asArray(Float.self)

        let reading = Linear(64, 64)
        try NFKMLXWeights.apply(try NFKMLXWeights.loadCheckpoint(url: saved).arrays.map { ($0.key, $0.value) }, to: reading)
        try NFKMLXSaveDirectory.write(reading, toDirectoryURL: release, release: release, copying: ["config.json"])
        XCTAssertEqual(try NFKMLXWeights.loadCheckpoint(url: saved).arrays["weight"]?.asArray(Float.self), expected)
        XCTAssertEqual(reading.weight.asArray(Float.self), expected)
    }

    func testAWriteCopiesTheListedFilesTheReleaseHolds() throws {
        try requireMLXRuntime()
        let root = try scratch()
        let release = try release(in: root)
        let manager = FileManager.default
        try manager.createSymbolicLink(atPath: release.appendingPathComponent("vocab.json").path,
                                       withDestinationPath: "tokenizer.json")
        let saved = release.appendingPathComponent("tuned")
        let net = Linear(2, 2)

        try NFKMLXSaveDirectory.write(net, toDirectoryURL: saved, release: release,
                                      copying: ["config.json", "vocab.json", "merges.txt"])
        XCTAssertEqual(try listing(saved), ["config.json", "model.safetensors", "vocab.json"])
        XCTAssertTrue(try isRegularFile(saved.appendingPathComponent("vocab.json")))
        let stored = try NFKMLXWeights.loadCheckpoint(url: saved.appendingPathComponent("model.safetensors")).arrays
        XCTAssertEqual(stored["weight"]?.asArray(Float.self), net.weight.asArray(Float.self))
    }

    func testASa2VAWriteCopiesTheTopLevelFilesThatAreNotWeights() throws {
        try requireMLXRuntime()
        let root = try scratch()
        let release = try release(in: root)
        try Data("{}".utf8).write(to: release.appendingPathComponent("model.safetensors.index.json"))
        let saved = root.appendingPathComponent("tuned")

        try NFKMLXSa2VA.write(Linear(2, 2), toDirectoryURL: saved, release: release)
        XCTAssertEqual(try listing(saved), ["config.json", "model.safetensors", "tokenizer.json"])
        try NFKMLXSa2VA.write(Linear(2, 2), toDirectoryURL: saved, release: release)
        XCTAssertEqual(try listing(saved), ["config.json", "model.safetensors", "tokenizer.json"],
                       "a second save replaces the first")
    }

    func testAWrittenFolderLinkedIntoTheReleaseIsRefused() throws {
        let root = try scratch()
        let release = try release(in: root)
        let manager = FileManager.default
        let target = root.appendingPathComponent("tuned"), elsewhere = root.appendingPathComponent("elsewhere")
        for directory in [target.appendingPathComponent("real"), elsewhere] {
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        try manager.createSymbolicLink(at: target.appendingPathComponent("linked"),
                                       withDestinationURL: release.appendingPathComponent("speech_tokenizer"))
        try manager.createSymbolicLink(at: target.appendingPathComponent("away"), withDestinationURL: elsewhere)

        assertNotWritable(try NFKMLXSaveDirectory.requireFoldersApart(of: ["linked/model.safetensors"], in: target,
                                                                      from: release))
        assertNotWritable(try NFKMLXSaveDirectory.requireFoldersApart(of: ["real/a.json", "linked/deeper/b.json"],
                                                                      in: target, from: release))
        let apart = ["real/model.safetensors", "away/model.safetensors", "unmade/model.safetensors", "config.json"]
        XCTAssertNoThrow(try NFKMLXSaveDirectory.requireFoldersApart(of: apart, in: target, from: release))
        let nested = release.appendingPathComponent("tuned")
        XCTAssertNoThrow(try NFKMLXSaveDirectory.requireFoldersApart(of: ["transformer/model.safetensors"], in: nested,
                                                                     from: release),
                         "a directory inside the release holds its own folders")
    }

    func testAWrittenFolderThatIsTheReleaseIsRefused() throws {
        let root = try scratch()
        let manager = FileManager.default
        let source = root.appendingPathComponent("transformer")
        try manager.createDirectory(at: source.appendingPathComponent("language_model"), withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: source.appendingPathComponent("config.json"))
        let before = try listing(root)

        assertNotWritable(try NFKMLXSaveDirectory.requireFoldersApart(of: ["transformer/model.safetensors"], in: root,
                                                                      from: source))
        assertNotWritable(try NFKMLXSaveDirectory.requireFoldersApart(of: ["transformer/language_model/model.safetensors"],
                                                                      in: root, from: source))
        XCTAssertNoThrow(try NFKMLXSaveDirectory.requireFoldersApart(of: ["language_model/model.safetensors"], in: root,
                                                                     from: source))
        assertNotWritable(try NFKMLXMusic3.quantizeRelease(at: source, to: root))
        XCTAssertEqual(try listing(root), before)
    }

    func testAWrittenFileTheReleaseLinksToIsRefused() throws {
        let root = try scratch()
        let manager = FileManager.default
        let source = root.appendingPathComponent("release"), target = root.appendingPathComponent("tuned")
        let blobs = root.appendingPathComponent("blobs")
        for directory in [source.appendingPathComponent("language_model"), source.appendingPathComponent("codec"), blobs,
                          target.appendingPathComponent("transformer/deeper"), target.appendingPathComponent("language_model"),
                          target.appendingPathComponent("codec")] {
            try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        let held = target.appendingPathComponent("language_model/model.safetensors")
        try Data("held".utf8).write(to: held)
        try Data("blob".utf8).write(to: blobs.appendingPathComponent("0a1b"))
        try Data("codec".utf8).write(to: source.appendingPathComponent("codec/model.safetensors"))
        try manager.createSymbolicLink(at: source.appendingPathComponent("vocoder"),
                                       withDestinationURL: target.appendingPathComponent("transformer"))
        try manager.createSymbolicLink(at: source.appendingPathComponent("language_model/model.safetensors"),
                                       withDestinationURL: held)
        try manager.createSymbolicLink(at: source.appendingPathComponent("config.json"),
                                       withDestinationURL: blobs.appendingPathComponent("0a1b"))
        try manager.createSymbolicLink(at: source.appendingPathComponent("gone"),
                                       withDestinationURL: root.appendingPathComponent("missing"))
        try manager.linkItem(at: source.appendingPathComponent("codec/model.safetensors"),
                             to: target.appendingPathComponent("codec/model.safetensors"))
        func check(_ file: String) throws {
            try NFKMLXSaveDirectory.requireFoldersApart(of: [file], in: target, from: source)
        }

        assertNotWritable(try check("transformer/diffusion_pytorch_model.safetensors"))
        assertNotWritable(try check("transformer/deeper/model.safetensors"))
        assertNotWritable(try check("language_model/model.safetensors"))
        XCTAssertNoThrow(try check("language_model/config.json"), "another file of the folder")
        XCTAssertNoThrow(try check("codec/model.safetensors"), "a hard link is another file")
        XCTAssertNoThrow(try check("unmade/model.safetensors"))
        XCTAssertNoThrow(try check("config.json"), "the link names a file elsewhere")
    }

    func testAMusicQuantizationIntoAFolderItsSourceLinksToIsRefusedBeforeAnythingIsRead() throws {
        let root = try scratch()
        let manager = FileManager.default
        let source = root.appendingPathComponent("release"), destination = root.appendingPathComponent("originals")
        try manager.createDirectory(at: source, withIntermediateDirectories: true)
        try manager.createDirectory(at: destination.appendingPathComponent("transformer"), withIntermediateDirectories: true)
        let weights = destination.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors")
        try Data("released".utf8).write(to: weights)
        try manager.createSymbolicLink(at: source.appendingPathComponent("transformer"),
                                       withDestinationURL: destination.appendingPathComponent("transformer"))
        let before = try listing(root)

        assertNotWritable(try NFKMLXMusic3.quantizeRelease(at: source, to: destination))
        XCTAssertEqual(try listing(root), before)
        XCTAssertEqual(try Data(contentsOf: weights), Data("released".utf8))
    }

    func testAMusicQuantizationIntoAFolderLinkedIntoItsSourceIsRefusedBeforeAnythingIsRead() throws {
        let root = try scratch()
        let manager = FileManager.default
        let source = root.appendingPathComponent("release"), destination = root.appendingPathComponent("quantized")
        try manager.createDirectory(at: source.appendingPathComponent("transformer"), withIntermediateDirectories: true)
        try manager.createDirectory(at: destination, withIntermediateDirectories: true)
        let weights = source.appendingPathComponent("transformer/diffusion_pytorch_model.safetensors")
        try Data("released".utf8).write(to: weights)
        try manager.createSymbolicLink(at: destination.appendingPathComponent("transformer"),
                                       withDestinationURL: source.appendingPathComponent("transformer"))
        let before = try listing(root)

        assertNotWritable(try NFKMLXMusic3.quantizeRelease(at: source, to: destination))
        XCTAssertEqual(try listing(root), before)
        XCTAssertEqual(try Data(contentsOf: weights), Data("released".utf8))
    }

    func testAMusicQuantizationOntoItsSourceIsRefusedBeforeAnythingIsRead() throws {
        let root = try scratch()
        let release = try release(in: root)
        try Data("terms".utf8).write(to: release.appendingPathComponent("LICENSE"))
        let before = try listing(release)

        assertNotWritable(try NFKMLXMusic3.quantizeRelease(at: release, to: release))
        XCTAssertEqual(try listing(release), before)
        XCTAssertEqual(try Data(contentsOf: release.appendingPathComponent("LICENSE")), Data("terms".utf8))
    }
}
