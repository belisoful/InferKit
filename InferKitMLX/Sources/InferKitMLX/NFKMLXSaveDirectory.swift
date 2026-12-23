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
    /// and the release holds. In place, the weights replace the release's and its other files stay.
    static func write(_ net: Module, toDirectoryURL directory: URL, release: URL, copying names: [String]) throws {
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        try NFKMLXWeights.save(net, to: directory.appendingPathComponent("model.safetensors"))
        guard placement(of: directory, against: release) != .same else {
            return
        }
        for name in names where manager.fileExists(atPath: release.appendingPathComponent(name).path) {
            try copyFile(at: release.appendingPathComponent(name), to: directory.appendingPathComponent(name))
        }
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
