//
//  NFKMLXHub.swift
//  InferKitMLX
//

import Foundation
import InferKit

/// Combines the core's Hugging Face download layer (`NFKHFHub`) with the MLX model registry
/// (`NFKMLXModelRegistry`): it downloads a model's weights from Hugging Face and builds the
/// registered MLX backend around them, in one call.
///
/// `NFKHFHub` lives in the dependency-free core and has no MLX; the registry is in this companion.
/// This helper is where they meet, so an Objective-C consumer gets a running MLX model from a
/// Hugging Face repo without writing Swift:
///
/// ```objc
/// // A Swift model was registered under "corridor-key" (its factory loads the weights URL).
/// NSError *error = nil;
/// id<NFKInferenceBackend> keyer =
///     [NFKMLXHub backendNamed:@"corridor-key"
///                        repo:@"org/corridor-key"
///                 weightsPath:@"model.safetensors"
///                    revision:nil
///           cacheDirectoryURL:nil
///                       error:&error];
/// ```
///
/// The `…error:` factory blocks on the network, so call it off the render thread; the `…completionHandler:`
/// peer runs the download on a background queue and delivers the backend (or an error) to the handler.
@objc(NFKMLXHub)
public final class NFKMLXHub: NSObject {

    /// Downloads `weightsPath` from the Hugging Face repo `repo` (caching under `cacheDirectoryURL`,
    /// or the default cache when nil) and builds the MLX backend registered under `modelName`, passing
    /// the local weights URL to its factory. Fails fast when no model is registered under the name, so
    /// a misconfiguration does not first spend a download.
    @objc(backendNamed:repo:weightsPath:revision:cacheDirectoryURL:error:)
    public static func backend(named modelName: String,
                               repo: String,
                               weightsPath: String,
                               revision: String?,
                               cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            guard NFKMLXModelRegistry.isModelRegistered(modelName) else {
                throw NSError(domain: NFKInferenceErrorDomain,
                              code: NFKInferenceError.error_InferenceNotReady.rawValue,
                              userInfo: [NSLocalizedDescriptionKey: "no MLX model is registered under '\(modelName)'"])
            }
            let weightsURL = try NFKMLXDownload.weightsURL(repo: repo, weightsPath: weightsPath,
                                                           revision: revision, cacheDirectoryURL: cacheDirectoryURL)
            return try NFKMLXModelRegistry.backend(named: modelName, weightsURL: weightsURL)
        }
    }

    /// The asynchronous form of ``backend(named:repo:weightsPath:revision:cacheDirectoryURL:)``: it runs
    /// the download on a background queue and delivers the built backend (or an error) to
    /// `completionHandler`, so the caller does not hand-thread the blocking download off the render
    /// thread. The handler runs on the download's background queue; a caller that needs the main thread
    /// hops there itself.
    @objc(backendNamed:repo:weightsPath:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(named modelName: String,
                               repo: String,
                               weightsPath: String,
                               revision: String?,
                               cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        guard NFKMLXModelRegistry.isModelRegistered(modelName) else {
            completionHandler(nil, NSError(domain: NFKInferenceErrorDomain,
                          code: NFKInferenceError.error_InferenceNotReady.rawValue,
                          userInfo: [NSLocalizedDescriptionKey: "no MLX model is registered under '\(modelName)'"]))
            return
        }
        NFKMLXDownload.backend(repo: repo, weightsPath: weightsPath, revision: revision,
                               cacheDirectoryURL: cacheDirectoryURL,
                               build: { try NFKMLXModelRegistry.backend(named: modelName, weightsURL: $0) },
                               completionHandler: completionHandler)
    }

    /// The hub the download factories use for `cacheDirectoryURL`: one over that folder, or over
    /// `NFKHFHub.defaultCacheDirectoryURL()` when nil. Its plans, statuses, and removals cover what the
    /// factories downloaded. A release a factory fetched is recorded complete in its snapshot, so
    /// `downloadStatus(repo:revision:paths: nil)` reads it, and
    /// `removalPlan(repo:revision:paths: nil)` removes it.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(hubWithCacheDirectoryURL:)
    public static func hub(cacheDirectoryURL: URL?) -> NFKHFHub {
        NFKMLXReleaseDownload.hub(cacheDirectoryURL: cacheDirectoryURL)
    }

    /// Downloads a catalog model's variant into the cache and builds the MLX backend registered under
    /// the variant's registry name (the descriptor's when the variant names none), passing the
    /// downloaded location: the file of a single-file source, or the snapshot folder of a release.
    ///
    /// @discussion The returned download reports progress and cancels. A nil `variantIdentifier`
    /// takes the default variant. The call fails at once, before any transfer, when the variant does
    /// not exist, names no registered model, or has no source. A source that requires conversion fails
    /// with `NFKDownloadErrorRequiresConversion`. The build plans with the variant's load overhead, as a
    /// catalog build does, so it takes the placement the variant's memory estimate states.
    /// `completionHandler` runs on a background queue after the download's last progress report.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendForModel:variant:cacheDirectoryURL:progressHandler:completionHandler:)
    @discardableResult
    public static func backend(for model: NFKModelDescriptor, variant variantIdentifier: String?,
                               cacheDirectoryURL: URL?, progressHandler: NFKDownloadProgressHandler?,
                               completionHandler: @escaping @Sendable ((any NFKInferenceBackend)?, Error?) -> Void) -> NFKDownload {
        let named: NFKModelVariant?? = variantIdentifier.map { (identifier: String) -> NFKModelVariant? in
            model.variants.first { (candidate: NFKModelVariant) -> Bool in candidate.identifier == identifier }
        }
        let variant: NFKModelVariant? = named ?? model.variants.first(where: \.isDefault) ?? model.variants.first
        let registryName = variant?.registryName ?? model.registryName
        let refusal: String?
        if variant == nil {
            refusal = "\(model.identifier) has no variant \(variantIdentifier ?? "")"
        } else if variant?.source == nil {
            refusal = "\(model.identifier) (\(variant?.identifier ?? "")) has no source to download"
        } else if registryName.map(NFKMLXModelRegistry.isModelRegistered) != true {
            refusal = "no MLX model is registered under '\(registryName ?? model.identifier)'"
        } else {
            refusal = nil
        }
        guard let variant, let source = variant.source, let registryName, refusal == nil else {
            let download = NFKDownload(progressHandler: progressHandler)
            let error = NSError(domain: NFKInferenceErrorDomain, code: NFKInferenceError.error_InferenceNotReady.rawValue,
                                userInfo: [NSLocalizedDescriptionKey: refusal ?? "the model cannot be downloaded"])
            download.beginActivity()
            download.endActivity(error: error)
            DispatchQueue.global(qos: .userInitiated).async { completionHandler(nil, error) }
            return download
        }
        let listed = source.localFilePaths
        let hub = hub(cacheDirectoryURL: cacheDirectoryURL)
        let hold = source.repository.flatMap { try? hub.holdSnapshot(repo: $0, revision: source.revision) }
        return hub.download(source: source, progressHandler: progressHandler) { url, error in
            defer { hold?.invalidate() }
            if let error {
                completionHandler(nil, error)
                return
            }
            do {
                var options = NFKMLXLoadOptions()
                options.loadOverheadBytes = NFKMLXModelDescriptors.loadOverheadBytes(of: variant)
                completionHandler(try NFKMLXModelRegistry.backend(named: registryName, weightsURL: url, loadOptions: options,
                                                                  listing: listed), nil)
            } catch {
                completionHandler(nil, error)
            }
        }
    }
}

/// Shared "download then build" plumbing over the core `NFKHFHub`, used by `NFKMLXHub` and by the
/// per-model `backendWithRepo:…` / `backendWithVariant:repo:…` factories so the download logic lives in
/// one place.
enum NFKMLXDownload {
    /// The local copy of `download`, a URL file of a release whose Hugging Face snapshot or URL download
    /// folder is `directory`: where the model cache holding that folder keeps it, else where the default
    /// cache keeps it, else nil.
    static func cachedURLFile(_ download: URL, besideSnapshot directory: URL, repository: String?) -> URL? {
        // The cache keeps a repository's snapshot at <cache>/<org>/<name>/<revision> and a URL
        // download at <cache>/@url/<host>/<digest>.
        var roots = [URL]()
        if let repository {
            var root = directory.deletingLastPathComponent()
            for _ in repository.split(separator: "/") { root = root.deletingLastPathComponent() }
            roots.append(root)
        }
        let urlFolder = directory.deletingLastPathComponent().deletingLastPathComponent()
        if urlFolder.lastPathComponent == "@url" {
            roots.append(urlFolder.deletingLastPathComponent())
        }
        roots.append(NFKHFHub.defaultCacheDirectoryURL())
        let source = NFKModelSource(kind: NFKModelSourceKindURL, repository: nil, revision: nil, url: download,
                                    layout: NFKModelSourceLayoutFile,
                                    files: [NFKModelFile(path: download.lastPathComponent, role: NFKModelFileRoleWeights)],
                                    requiresConversion: false, extensions: nil)
        for root in roots {
            let status = NFKHFHub(cacheDirectoryURL: root).downloadStatus(source: source)
            if status.presence == .complete, let local = status.localURL {
                return local
            }
        }
        return nil
    }

    /// Downloads `weightsPath` from the Hugging Face `repo` (caching under `cacheDirectoryURL`, or the
    /// default cache when nil) and returns the local file URL. Blocking on the network; call off the
    /// render thread. A load after an unload reads the cache only (`NFKHFHub.fetchFile(repo:revision:path:)`).
    static func weightsURL(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?) throws -> URL {
        let hub = NFKHFHub(cacheDirectoryURL: cacheDirectoryURL ?? NFKHFHub.defaultCacheDirectoryURL())
        let hold = try hub.holdRelease(repo: repo, revision: revision)
        defer { hold?.invalidate() }
        return try hub.fetchFile(repo: repo, revision: revision, path: weightsPath)
    }

    /// Asynchronous "download then build": fetches `weightsPath` on a background queue over the core's
    /// async `NFKHFHub` download, then calls `build` with the local URL and delivers the backend (or the
    /// error) to `completionHandler` on that queue. The download current on the calling thread observes
    /// the fetch and finishes when the backend is delivered. Shared by `NFKMLXHub` and the per-model
    /// `backendWithRepo:…completionHandler:` / `backendWithVariant:repo:…completionHandler:` factories so
    /// the async plumbing lives in one place. The file's snapshot is held from before the download until
    /// the build returns. The backend can unload and load again from the downloaded
    /// file (`NFKMLXReload.reloadable(_:)`), and a load after the file is removed fails with
    /// `NFKMLXReloadError.modelFilesRemoved`.
    static func backend(repo: String, weightsPath: String, revision: String?, cacheDirectoryURL: URL?,
                        build: @escaping (URL) throws -> any NFKInferenceBackend,
                        completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        let hub = NFKHFHub(cacheDirectoryURL: cacheDirectoryURL ?? NFKHFHub.defaultCacheDirectoryURL())
        let download = NFKDownload.current
        download?.beginActivity()
        let hold = try? hub.holdSnapshot(repo: repo, revision: revision)
        let finish = { (backend: (any NFKInferenceBackend)?, error: Error?) in
            hold?.invalidate()
            download?.endActivity(error: error)
            completionHandler(backend, error)
        }
        hub.downloadRepo(repo, revision: revision, path: weightsPath, sha256: nil) { url, error in
            if let error {
                finish(nil, error)
                return
            }
            guard let url else {
                finish(nil, NSError(domain: NFKInferenceErrorDomain,
                    code: NFKInferenceError.error_InferenceNotReady.rawValue,
                    userInfo: [NSLocalizedDescriptionKey: "the download returned no file URL"]))
                return
            }
            do {
                finish(try NFKMLXReload.reloadable(loadOptions: nil, reading: url) { try build(url) }, nil)
            } catch {
                finish(nil, error)
            }
        }
    }
}

extension NFKHFHub {

    /// Holds the snapshot of `repo` at `revision` in use (`holdSnapshot(repo:revision:)`), so a trim
    /// another download runs cannot evict the files fetched first while the release's other files are
    /// fetched and the build reads them.
    ///
    /// @discussion Inside ``NFKMLXBuildHolds/keeping(_:)``, which every download factory and every load
    /// after an unload opens, the scope keeps the hold until the build returns, and this returns nil.
    /// Outside one it returns the hold, which the caller invalidates when its fetch returns.
    func holdRelease(repo: String, revision: String?) throws -> NFKHFHubSnapshotHold? {
        let hold = try holdSnapshot(repo: repo, revision: revision)
        return NFKMLXBuildHolds.adopt(hold) ? nil : hold
    }

    /// The local URL of `path` in `repo`, downloaded when it is not cached. Inside a load after an unload
    /// (`NFKMLXReload.reloading(_:)`) the file comes from the cache only: a file missing from it throws
    /// `NFKMLXReloadError.modelFilesRemoved`, and no request is made. Every download helper in the package
    /// fetches through this method, which notes the file in a recording build's record (`NFKMLXFileReads`).
    func fetchFile(repo: String, revision: String?, path: String) throws -> URL {
        guard NFKMLXReload.isReloading else {
            let local = try downloadRepo(repo, revision: revision, path: path, sha256: nil)
            NFKMLXFileReads.note(local)
            return local
        }
        guard isCachedRepo(repo, revision: revision, path: path),
              let local = localURL(forRepo: repo, revision: revision, path: path) else {
            throw NFKMLXReload.modelFilesRemovedError(path: path, source: repo)
        }
        return local
    }
}

extension NFKModelSource {

    /// The paths of the files the source holds itself, relative to its folder: every listed file but one
    /// fetched from another repository or URL.
    var localFilePaths: [String] {
        files.filter { !$0.overridesSource }.map(\.path)
    }
}

/// The snapshot holds a build keeps until it returns.
///
/// @discussion A download factory fetches a release and then builds from the fetched files. A hold that
/// ended with the fetch would leave a window in which a trim another download runs deletes the files the
/// build has yet to read. ``keeping(_:)`` opens a scope on the calling task; ``NFKHFHub/holdRelease(repo:revision:)``
/// hands each hold it takes to the open scope, and the scope ends them when the build returns.
final class NFKMLXBuildHolds: @unchecked Sendable {

    @TaskLocal private static var current: NFKMLXBuildHolds?

    private let lock = NSLock()
    private var holds = [NFKHFHubSnapshotHold]()

    /// Runs `build` keeping every release hold taken inside it until it returns. Inside an open scope it
    /// joins that scope.
    static func keeping<T>(_ build: () throws -> T) rethrows -> T {
        guard current == nil else {
            return try build()
        }
        let scope = NFKMLXBuildHolds()
        defer { scope.invalidate() }
        return try $current.withValue(scope, operation: build)
    }

    /// Hands `hold` to the scope open on the calling task; false when none is open.
    static func adopt(_ hold: NFKHFHubSnapshotHold) -> Bool {
        guard let current else {
            return false
        }
        current.lock.withLock { current.holds.append(hold) }
        return true
    }

    private func invalidate() {
        let ended = lock.withLock { () -> [NFKHFHubSnapshotHold] in
            defer { holds.removeAll() }
            return holds
        }
        ended.forEach { $0.invalidate() }
    }
}
