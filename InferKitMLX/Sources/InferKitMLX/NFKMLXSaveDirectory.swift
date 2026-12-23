import Foundation
import MLXNN

/// Where a directory a save writes lies against the release the save copies from, and the writes.
///
/// @discussion The two directories are compared by file identity after their symbolic links resolve. A link
/// to the release, a path through `/private`, and a name that differs only in case each read as the release.
/// A component of the written directory that does not exist yet is taken as named.
///
/// A save into the release itself is a save in place. Each file it writes is written whole beside its
/// destination and then renamed over it, so a save that stops part way leaves every file as it was or as
/// the save meant it.
enum NFKMLXSaveDirectory {
    enum Placement: Equatable {
        case apart
        case same
        case inside
    }

    static func placement(of directory: URL, against release: URL) -> Placement {
        guard let releaseIdentity = identity(resolved(release)) else {
            return .apart
        }
        var candidate = resolved(directory)
        var placement = Placement.same
        while true {
            if let found = identity(candidate), found.isEqual(releaseIdentity) {
                return placement
            }
            guard candidate.pathComponents.count > 1 else {
                return .apart
            }
            candidate.deleteLastPathComponent()
            placement = .inside
        }
    }

    /// - Throws: `NFKMLXError.checkpointNotWritable` for a directory that is `release` itself.
    static func requireApart(_ directory: URL, from release: URL) throws {
        guard placement(of: directory, against: release) != .same else {
            throw NFKMLXError.checkpointNotWritable(
                "\(directory.lastPathComponent) is the release itself; name another directory")
        }
    }

    /// - Throws: `NFKMLXError.checkpointNotWritable` for a directory that lies inside `release`.
    static func requireNotInside(_ directory: URL, of release: URL) throws {
        guard placement(of: directory, against: release) != .inside else {
            throw NFKMLXError.checkpointNotWritable(
                "\(directory.lastPathComponent) lies inside the release \(release.lastPathComponent); name a directory outside it")
        }
    }

    /// - Throws: `NFKMLXError.checkpointNotWritable` when the folder of one of `files`, paths under
    ///   `directory` that the caller writes, is the release or lies in it: reached through a symbolic link, or
    ///   because `directory` holds the release. A file written there would land among the release's own. A
    ///   `directory` inside the release holds its own folders, which pass. Also thrown when one of `files` is
    ///   a file the release reads through a symbolic link of its own, or lies in a folder it reads that way.
    static func requireFoldersApart(of files: [String], in directory: URL, from release: URL) throws {
        let root = resolved(directory)
        let isNested = placement(of: directory, against: release) == .inside
        let linked = linkedItems(of: release)
        for file in files {
            let folder = (file as NSString).deletingLastPathComponent
            let place = resolved(directory.appendingPathComponent(folder))
            let isLinked = place.path != root.appendingPathComponent(folder).standardizedFileURL.path
            let isOwnFolder = isNested && !isLinked
            guard isOwnFolder || placement(of: place, against: release) == .apart else {
                throw NFKMLXError.checkpointNotWritable(
                    "\(folder) in \(directory.lastPathComponent) is part of the release; name another directory")
            }
            let name = (file as NSString).lastPathComponent
            guard !linked.contains(where: { reaches($0, fileNamed: name, in: place) }) else {
                throw NFKMLXError.checkpointNotWritable(
                    "\(file) in \(directory.lastPathComponent) is a file the release links to; name another directory")
            }
        }
    }

    /// What the symbolic links under `release` name, each resolved. A link whose target is missing is left out.
    private static func linkedItems(of release: URL) -> [URL] {
        let keys: [URLResourceKey] = [.isSymbolicLinkKey]
        guard let walker = FileManager.default.enumerator(at: resolved(release), includingPropertiesForKeys: keys) else {
            return []
        }
        var items = [URL]()
        for case let entry as URL in walker {
            let isLink = (try? entry.resourceValues(forKeys: [.isSymbolicLinkKey]))?.isSymbolicLink ?? false
            let target = entry.resolvingSymlinksInPath()
            if isLink, identity(target) != nil {
                items.append(target)
            }
        }
        return items
    }

    /// Whether `item`, a file or folder a release links to, is the file `name` in the folder `place` or a
    /// folder that holds it. A file is matched by its folder and its name, so a hard link to it is another file.
    private static func reaches(_ item: URL, fileNamed name: String, in place: URL) -> Bool {
        let isFolder = (try? item.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory ?? false
        if isFolder {
            return placement(of: place, against: item) != .apart
        }
        guard item.lastPathComponent.caseInsensitiveCompare(name) == .orderedSame else {
            return false
        }
        return placement(of: place, against: item.deletingLastPathComponent()) == .same
    }

    /// Writes the file at `url` through `write`, which is handed a new path beside it. The finished file takes
    /// `url`'s place in one rename, so `url` holds its old content or the new and never part of either. A
    /// symbolic link at `url` is replaced, and the file it names is left as it is.
    static func replacing(_ url: URL, write: (URL) throws -> Void) throws {
        let suffix = url.pathExtension.isEmpty ? "" : "." + url.pathExtension
        let scratch = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString)\(suffix)")
        do {
            try write(scratch)
            guard rename(scratch.path, url.path) == 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
        } catch {
            try? FileManager.default.removeItem(at: scratch)
            throw error
        }
    }

    /// Copies `source` to `destination`, replacing what is there. A symbolic link is copied as the file it
    /// names, so a release held as links into a hub cache saves as regular files. A source that names the
    /// file already at `destination` leaves it in place.
    static func copyFile(at source: URL, to destination: URL) throws {
        let file = source.resolvingSymlinksInPath()
        if let held = identity(destination), let named = identity(file), held.isEqual(named) {
            return
        }
        try replacing(destination) { try FileManager.default.copyItem(at: file, to: $0) }
    }

    /// Writes `net` as `model.safetensors` in `directory`, beside those files of `release` that `names` lists
    /// and the release holds. In place, the weights replace the release's, numbered parts included, and its
    /// other files stay.
    static func write(_ net: Module, toDirectoryURL directory: URL, release: URL, copying names: [String]) throws {
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        try NFKMLXWeights.save(net, to: directory.appendingPathComponent("model.safetensors"))
        guard placement(of: directory, against: release) != .same else {
            try removeReplacedParts(in: directory)
            return
        }
        for name in names where manager.fileExists(atPath: release.appendingPathComponent(name).path) {
            try copyFile(at: release.appendingPathComponent(name), to: directory.appendingPathComponent(name))
        }
    }

    /// Removes `model.safetensors.index.json` from `directory` and the weight parts it names, which a
    /// `model.safetensors` saved in place replaces.
    ///
    /// @discussion The index goes first, so a removal that stops part way leaves a directory that reads as the
    /// saved file alone. A part is removed by the name the index gives it and only from `directory` itself. A
    /// part held as a symbolic link loses the link, and the file it names stays.
    static func removeReplacedParts(in directory: URL) throws {
        let manager = FileManager.default
        let index = directory.appendingPathComponent("model.safetensors.index.json")
        guard let data = try? Data(contentsOf: index),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let weightMap = json["weight_map"] as? [String: String] else {
            return
        }
        try manager.removeItem(at: index)
        for name in Set(weightMap.values).sorted() where isReplacedPartName(name) {
            let part = directory.appendingPathComponent(name)
            // attributesOfItem reads a link itself, so a part whose link no longer resolves is removed too.
            if (try? manager.attributesOfItem(atPath: part.path)) != nil {
                try manager.removeItem(at: part)
            }
        }
    }

    /// Whether an index's entry names a weight file of the directory other than the saved one.
    private static func isReplacedPartName(_ name: String) -> Bool {
        let url = URL(fileURLWithPath: name)
        return url.lastPathComponent == name && url.pathExtension == "safetensors" && name != "model.safetensors"
    }

    /// `url` with the symbolic links of its deepest existing ancestor resolved.
    private static func resolved(_ url: URL) -> URL {
        var existing = url.standardizedFileURL
        var missing = [String]()
        while existing.pathComponents.count > 1, !FileManager.default.fileExists(atPath: existing.path) {
            missing.insert(existing.lastPathComponent, at: 0)
            existing.deleteLastPathComponent()
        }
        return missing.reduce(existing.resolvingSymlinksInPath()) { $0.appendingPathComponent($1) }
    }

    private static func identity(_ url: URL) -> NSObjectProtocol? {
        (try? url.resourceValues(forKeys: [.fileResourceIdentifierKey]))?.fileResourceIdentifier
    }
}
