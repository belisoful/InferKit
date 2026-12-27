//
//  NFKMLXRuntime.swift
//  InferKitMLX
//
//  Objective-C access to MLX's global runtime knobs. mlx-swift exposes these as free functions and a
//  `GPU` enum, neither of which bridges to Objective-C (free functions and Swift enums are not `@objc`).
//  These thin `NSObject` wrappers make the ones an Objective-C consumer needs — reproducible seeding and
//  GPU memory management — callable from Objective-C. A Swift caller can keep using `MLX.seed` / `MLX.GPU`
//  directly.
//

import Foundation
import InferKit
import MLX

/// Objective-C access to MLX's global random seed. Seeding makes weight initialization and any sampling
/// reproducible across runs, so two runs with the same seed produce identical results.
@objc(NFKMLXRandom)
public final class NFKMLXRandom: NSObject {

    /// Seeds MLX's global random state. Objective-C: `[NFKMLXRandom seed:42]`.
    @objc public static func seed(_ value: UInt64) {
        MLX.seed(value)
    }
}

/// The arithmetic of the operations whose result depends on how they are computed: a flash attention's
/// exponentials; the softmax of an eager, math, upcast, or sink attention and of a mixture-of-experts router; a
/// router's kept-weight sum; a half-precision forward's layer norms, over a half-precision or a float32 input;
/// and the float32 exponentials a reference forms with `torch.exp`, a diffusion model's timestep frequencies and
/// a state-space layer's decay rates. GELU and SiLU at a half precision compute PyTorch's arithmetic on the GPU
/// in either mode, and take MLX operations, which round each multiply-add, on the CPU stream. Each mode's
/// measured precision and its overall time per model are in `Docs/examples.md` ("Half-precision arithmetic").
@objc(NFKMLXArithmetic)
public enum NFKMLXArithmetic: Int {

    /// MLX's own kernels: `exp`, `softmax`, `sum`, and `MLXFast.layerNorm` in float32 rounded once. It is the
    /// default.
    /// - Speed: MLX's.
    /// - Precision: 24% of float32 exponentials, about 1 in 4,000 float16 layer-norm outputs, and most float32
    ///   layer-norm outputs differ from PyTorch's, so a forward sits farther from the PyTorch reference's.
    /// - Grounding DINO computes its layer norms, sigmoids, logarithms, and sine embeddings with PyTorch's
    ///   arithmetic in this mode too.
    @objc(NFKMLXArithmeticFast) case fast = 0

    /// PyTorch's CPU arithmetic in Metal kernels: Sleef's `expf`, the softmax's sum in torch's lane order, and the
    /// layer norm's Welford moments in torch's order, read in 8-wide vectors from a half-precision input and in
    /// 4-wide vectors from a float32 one. The half-precision parity tests run in it.
    /// - Precision: each exponential, softmax, and layer-norm output equals PyTorch's.
    /// - Speed: the exponential and a half-precision layer norm run near MLX's speed, the softmax takes up to
    ///   twice MLX's time, and a float32 layer norm 4.4 to 4.9 times.
    @objc(NFKMLXArithmeticReference) case reference = 1
}

/// Objective-C access to the half-precision arithmetic InferKitMLX selects at run time.
@objc(NFKMLXHalfPrecision)
public final class NFKMLXHalfPrecision: NSObject {

    private static let lock = NSLock()
    private static var storedArithmetic = NFKMLXArithmetic.fast

    /// The arithmetic a forward computes (``NFKMLXArithmetic``), ``NFKMLXArithmetic/fast`` unless set. A forward
    /// reads it as it builds its graph, so a change applies to the forwards that start after it.
    /// Objective-C: `NFKMLXHalfPrecision.arithmetic = NFKMLXArithmeticReference;`.
    ///
    /// Introduced in InferKit 0.4.0.
    @objc public static var arithmetic: NFKMLXArithmetic {
        get { lock.withLock { storedArithmetic } }
        set { lock.withLock { storedArithmetic = newValue } }
    }
}

/// Objective-C access to MLX GPU memory management: the cache and soft-memory limits, cache clearing, and
/// live memory statistics. A production app running large models uses these to cap memory and avoid
/// out-of-memory, and to observe usage. All values are in bytes.
///
/// @discussion MLX ends the process at its first memory call when it has no Metal library, and holds no
/// memory then. Where ``metalLibraryURL`` is nil:
/// - ``activeMemory``, ``cacheMemory``, ``peakMemory``, ``reclaimableMemory``, ``cacheLimit`` and
///   ``memoryLimit`` → 0.
/// - ``setCacheLimit(_:)``, ``setMemoryLimit(_:)``, ``clearCache()``, ``synchronize()`` and
///   ``resetPeakMemory()`` → return without calling MLX.
@objc(NFKMLXGPU)
public final class NFKMLXGPU: NSObject {

    private static let libraryLock = NSLock()
    private static var libraryWasFound = false

    /// Whether MLX has a Metal library to load.
    ///
    /// @discussion A found library is remembered, so a later read costs one lock. A miss is looked up
    /// again at the next read, because a bundle that carries the library can load later.
    static var hasMetalLibrary: Bool {
        if libraryLock.withLock({ libraryWasFound }) {
            return true
        }
        guard metalLibraryURL != nil else {
            return false
        }
        libraryLock.withLock { libraryWasFound = true }
        return true
    }

    /// `body`'s answer where MLX has a Metal library, and `fallback` where it has none.
    static func withMetalLibrary<T>(found: Bool = NFKMLXGPU.hasMetalLibrary, otherwise fallback: T,
                                    _ body: () -> T) -> T {
        found ? body() : fallback
    }

    /// The Metal library MLX loads at its first evaluation, or nil when none is where the loader looks.
    ///
    /// Mirrors MLX's own search order: `mlx.metallib` beside the binary MLX is linked into, then under
    /// that binary's `Resources`, then `default.metallib` inside a `mlx-swift_Cmlx.bundle` beside the
    /// main bundle, in any loaded bundle's resources, or in a framework with that identifier, then
    /// `Resources/default.metallib` beside the binary, then the working directory. The dynamic
    /// `InferKitMLX.framework` carries `Resources/mlx.metallib`, the second place, so it loads its own
    /// library ahead of any `mlx-swift_Cmlx.bundle` the host app ships. MLX needs the
    /// library whether or not anything runs on the GPU, and a missing one surfaces only at the first
    /// evaluation (as an abort in a test process), so this is the check to run before the first array
    /// is touched. `Tools/mlx-metallib.sh` places one for a SwiftPM test run. Objective-C:
    /// `NFKMLXGPU.metalLibraryURL`.
    @objc public static var metalLibraryURL: URL? {
        let manager = FileManager.default
        func existing(_ url: URL?) -> URL? {
            guard let url, manager.fileExists(atPath: url.path) else { return nil }
            return url
        }
        func inBundle(_ url: URL) -> URL? {
            guard existing(url) != nil, let resources = Bundle(url: url)?.resourceURL else { return nil }
            return existing(resources.appendingPathComponent("default.metallib"))
        }

        let binaryDirectory = Bundle(for: MLXArray.self).executableURL?.deletingLastPathComponent()
        if let url = existing(binaryDirectory?.appendingPathComponent("mlx.metallib")) { return url }
        if let url = existing(binaryDirectory?.appendingPathComponent("Resources/mlx.metallib")) { return url }

        let bundleName = "mlx-swift_Cmlx"
        if let url = inBundle(Bundle.main.bundleURL.appendingPathComponent("\(bundleName).bundle")) { return url }
        for bundle in Bundle.allBundles {
            guard let resources = bundle.resourceURL else { continue }
            if let url = inBundle(resources.appendingPathComponent("\(bundleName).bundle")) { return url }
        }
        for framework in Bundle.allFrameworks where framework.bundleIdentifier == bundleName {
            guard let resources = framework.resourceURL else { continue }
            if let url = existing(resources.appendingPathComponent("default.metallib")) { return url }
        }

        if let url = existing(binaryDirectory?.appendingPathComponent("Resources/default.metallib")) { return url }
        return existing(URL(fileURLWithPath: "default.metallib"))
    }

    /// Throws ``NFKMLXError/metalLibraryNotFound`` when `url` is nil. A weights load calls it with
    /// ``metalLibraryURL``, so a process without the library gets an error where MLX would end it.
    static func requireMetalLibrary(at url: URL? = metalLibraryURL) throws {
        guard url != nil else {
            throw NFKMLXError.metalLibraryNotFound
        }
    }

    /// Bytes currently allocated to live arrays.
    @objc public static var activeMemory: Int { withMetalLibrary(otherwise: 0) { MLX.Memory.activeMemory } }

    /// Bytes held in the reusable buffer cache (not yet returned to the system).
    @objc public static var cacheMemory: Int { withMetalLibrary(otherwise: 0) { MLX.Memory.cacheMemory } }

    /// The high-water mark of active memory since the last ``resetPeakMemory()``.
    @objc public static var peakMemory: Int { withMetalLibrary(otherwise: 0) { MLX.Memory.peakMemory } }

    /// The current buffer-cache size limit.
    @objc public static var cacheLimit: Int { withMetalLibrary(otherwise: 0) { MLX.Memory.cacheLimit } }

    /// The current soft memory limit.
    @objc public static var memoryLimit: Int { withMetalLibrary(otherwise: 0) { MLX.Memory.memoryLimit } }

    /// Sets the buffer-cache size limit in bytes (0 disables caching).
    @objc public static func setCacheLimit(_ bytes: Int) {
        withMetalLibrary(otherwise: ()) { MLX.Memory.cacheLimit = bytes }
    }

    /// Sets the soft memory limit in bytes; allocations beyond it try to free cache first.
    @objc public static func setMemoryLimit(_ bytes: Int) {
        withMetalLibrary(otherwise: ()) { MLX.Memory.memoryLimit = bytes }
    }

    /// Returns the buffer cache to the system.
    @objc public static func clearCache() {
        withMetalLibrary(otherwise: ()) { MLX.Memory.clearCache() }
    }

    /// Waits for work already sent to the GPU to finish.
    ///
    /// Changing the buffer-cache limit trims the cache, and mlx-swift writes the limit twice on the
    /// first read of it in a process. A trim frees buffers that in-flight work is still reading, so
    /// a cache change made while the GPU is busy corrupts whatever runs next. Draining the stream
    /// first is what makes ``setCacheLimit(_:)`` safe to call around a piece of work. See
    /// `Docs/mlx-runtime-hazards.md`.
    ///
    /// - Since: 0.3.1
    @objc public static func synchronize() {
        withMetalLibrary(otherwise: ()) { MLX.Stream.gpu.synchronize() }
    }

    /// Resets ``peakMemory`` to the current active memory.
    @objc public static func resetPeakMemory() {
        // The one `MLX.GPU` member this file still uses: the memory getters and limits all moved to
        // `MLX.Memory`, but it has no reset, and this call carries no deprecation attribute.
        withMetalLibrary(otherwise: ()) { MLX.GPU.resetPeakMemory() }
    }

    // MARK: What the machine has

    /// The host's physical memory in bytes.
    ///
    /// @discussion Apple Silicon is unified, so this is the pool the weights, the key-value cache and
    /// the rest of the app all draw from. It is the honest ceiling for "will this model fit", where
    /// ``memoryLimit`` is only what MLX has been told to respect.
    @objc public static var physicalMemory: Int { MLX.GPU.deviceInfo().memorySize }

    /// Metal's recommended working-set size in bytes, or 0 when there is no Metal device.
    ///
    /// @discussion This is the amount Metal expects a process to keep resident without the system
    /// starting to evict, so it is the budget a model should be sized against rather than
    /// ``physicalMemory``. It is well below the physical total on every configuration.
    @objc public static var recommendedWorkingSetSize: Int {
        MLX.GPU.maxRecommendedWorkingSetBytes() ?? 0
    }

    /// Bytes that could be returned to the system right now without freeing a live array — the buffer
    /// cache, which ``clearCache()`` reclaims.
    ///
    /// @discussion A caller deciding whether to unload a model asks this first: cache is reclaimable,
    /// active memory is not, and the two are worth distinguishing before evicting anything.
    @objc public static var reclaimableMemory: Int { cacheMemory }

    /// How much of ``recommendedWorkingSetSize`` is already spoken for, in `0...1`, or a negative
    /// value when Metal reports no recommendation.
    ///
    /// @discussion Crossing a watermark is the signal to unload a model or shrink a prefill chunk.
    /// The numerator is active memory alone, since the cache is reclaimable.
    @objc public static var memoryPressure: Double {
        let budget = recommendedWorkingSetSize
        guard budget > 0 else { return -1 }
        return Double(activeMemory) / Double(budget)
    }

    /// The GPU architecture name Metal reports, for a log line or a bug report.
    @objc public static var deviceArchitecture: String { MLX.GPU.deviceInfo().architecture }

    /// The machine's measured memory bandwidth in bytes per second, timed by reading a large array —
    /// what a decode step does to the weights — so it is a property of this machine rather than a
    /// tabulated per-chip number. The reading is process-cached; ``resetMeasuredBandwidth()`` clears it.
    ///
    /// @discussion No sysctl reports this, so it is probed. The probe must read enough to be past
    /// launch overhead and the caches, which is why the size derives from the working-set budget when
    /// not given. This is the config-free machine reading `NFKMLXModelSizing.decodeCeiling` divides by
    /// the bytes a token reads; it lives here so Objective-C reaches it beside the other machine
    /// properties.
    @objc(measuredMemoryBandwidthWithMegabytes:repetitions:)
    public static func measuredMemoryBandwidth(megabytes: Int, repetitions: Int) -> Double {
        NFKMLXModelSizing.measuredMemoryBandwidth(megabytes: megabytes > 0 ? megabytes : nil,
                                                  repetitions: repetitions)
    }

    /// The measured memory bandwidth at the probe's own defaults (`[NFKMLXGPU measuredMemoryBandwidth]`).
    @objc public static var measuredMemoryBandwidth: Double {
        NFKMLXModelSizing.measuredMemoryBandwidth()
    }

    /// Clears the process-cached bandwidth reading, so the next probe measures again. Test order
    /// matters here: a small probe measured first would otherwise be reported for every later reading.
    @objc public static func resetMeasuredBandwidth() {
        NFKMLXModelSizing.resetMeasuredBandwidth()
    }

    // MARK: Standing limits

    /// The default standing cache cap: 256 MB.
    ///
    /// @discussion MLX's buffer cache grows to hold whatever the largest recent allocation needed, and
    /// it is not returned between models. A process that loads several models in sequence accumulates
    /// that, and the accumulation starves the next large forward — which surfaces as a Metal
    /// command-buffer timeout, a process kill rather than an error. A standing cap is the version of
    /// ``clearCache()`` that does not have to be remembered at every boundary.
    @objc public static let defaultCacheCap = 256 * 1024 * 1024

    /// Applies a standing cache cap of ``defaultCacheCap`` and a soft memory limit at 85% of Metal's
    /// recommended working set.
    ///
    /// @discussion An app that loads more than one model calls this once at startup. The cache cap
    /// bounds what MLX holds between allocations; the memory limit means allocations past it free
    /// cache before growing.
    ///
    /// Introduced in InferKit 0.1.0.
    ///
    /// Objective-C: `[NFKMLXGPU applyStandingLimits]`, or
    /// `applyStandingLimitsWithCacheBytes:fractionOfRecommendedWorkingSet:` to choose them. The two
    /// are separate methods rather than one with defaults, because a Swift default argument does not
    /// bridge — an Objective-C caller would otherwise have to spell out both every time.
    @objc public static func applyStandingLimits() {
        applyStandingLimits(cacheBytes: defaultCacheCap, fractionOfRecommendedWorkingSet: 0.85)
    }

    /// Applies a standing cache cap and a soft memory limit, both chosen by the caller.
    ///
    /// - Parameters:
    ///   - cacheBytes: the buffer-cache cap.
    ///   - fractionOfRecommendedWorkingSet: the share of Metal's recommendation to allow as the soft
    ///     limit, in `0...1`. Pass 0 to leave the memory limit alone.
    ///
    /// Introduced in InferKit 0.1.0.
    @objc(applyStandingLimitsWithCacheBytes:fractionOfRecommendedWorkingSet:)
    public static func applyStandingLimits(cacheBytes: Int,
                                           fractionOfRecommendedWorkingSet: Double) {
        setCacheLimit(max(cacheBytes, 0))
        let budget = recommendedWorkingSetSize
        let fraction = min(max(fractionOfRecommendedWorkingSet, 0), 1)
        if budget > 0 && fraction > 0 {
            setMemoryLimit(Int(Double(budget) * fraction))
        }
    }

    // MARK: Wired memory

    /// Runs `body` with a raised wired-memory limit, which keeps `bytes` of the working set resident
    /// rather than pageable for the duration.
    ///
    /// @discussion Wiring the weights of a model that is about to run repeatedly stops the system
    /// paging them back out between calls. The limit is scoped: it is released when `body` returns,
    /// so a caller cannot leak a raised limit past the work that needed it.
    ///
    /// This is deliberately **not** exposed to Objective-C, and there is deliberately no
    /// `setWiredLimit:`. mlx-swift 0.31.6 admits a wired limit only through an async, scoped ticket —
    /// its synchronous `withWiredLimit` is deprecated and a documented no-op — so a persistent setter
    /// could only be a knob that silently did nothing.
    ///
    /// Introduced in InferKit 0.1.0.
    public static func withWiredLimit<R>(_ bytes: Int,
                                         _ body: () async throws -> R) async rethrows -> R {
        let ticket = WiredMemoryTicket(size: max(bytes, 0), policy: wiredPolicy,
                                       manager: .shared, kind: .active)
        return try await ticket.withWiredLimit(body)
    }

    // One policy identity for the whole package, so concurrent tickets sum against each other rather
    // than each admitting itself in isolation. A fresh `WiredSumPolicy()` per call would mint a new
    // identity every time and defeat the manager's accounting.
    private static let wiredPolicy = WiredSumPolicy(
        id: UUID(uuidString: "3F2A6C41-9E5B-4D18-A7C0-5B2E1F84D963")!)
}

extension NFKMLXGPU: NFKServingRuntimeStatus {

    /// The name `NFKInferenceServer`'s status route reports MLX under. Introduced in InferKit 0.4.0.
    @objc public static var runtimeStatusName: String { "mlx" }

    /// MLX's memory now, for `NFKInferenceServer`'s status route: active, cached, and peak bytes, and
    /// the soft memory limit. MLX aborts at its first memory reading in a process without its Metal
    /// library, so such a process reports only that the library is missing. Introduced in
    /// InferKit 0.4.0.
    @objc public static var runtimeStatus: [String: Any] {
        guard metalLibraryURL != nil else {
            return ["metal_library_found": false]
        }
        // The cache limit is left out: mlx-swift's getter sets the limit twice on its first read,
        // which trims the cache under a run in flight.
        return ["metal_library_found": true,
                "active_memory_bytes": activeMemory,
                "cache_memory_bytes": cacheMemory,
                "peak_memory_bytes": peakMemory,
                "memory_limit_bytes": memoryLimit]
    }

    /// The bytes MLX's buffer cache holds now, which ``releaseCachedMemory()`` returns, or -1 without MLX's
    /// Metal library. Introduced in InferKit 0.4.0.
    @objc public static var cachedByteCount: Int {
        metalLibraryURL == nil ? -1 : cacheMemory
    }

    /// Returns MLX's buffer cache to the system once the GPU stream has drained, which
    /// `NFKInferenceServer` asks for after it unloads a model. A process without MLX's Metal library
    /// has no cache and is left alone. Introduced in InferKit 0.4.0.
    @objc public static func releaseCachedMemory() {
        guard metalLibraryURL != nil else {
            return
        }
        synchronize()
        clearCache()
    }

    /// MLX's active memory, which `NFKInferenceServer` reads before and after it builds a hosted model, or
    /// -1 in a process without MLX's Metal library. Introduced in InferKit 0.4.0.
    @objc public static var allocatedByteCount: Int {
        metalLibraryURL != nil ? activeMemory : -1
    }

    /// MLX's peak memory since ``resetPeakAllocatedByteCount()``, or -1 in a process without MLX's Metal
    /// library. Introduced in InferKit 0.4.0.
    @objc public static var peakAllocatedByteCount: Int {
        metalLibraryURL != nil ? peakMemory : -1
    }

    /// Resets MLX's peak memory to its active memory, which `NFKInferenceServer` does before it builds a
    /// hosted model. Does nothing without MLX's Metal library. Introduced in InferKit 0.4.0.
    @objc public static func resetPeakAllocatedByteCount() {
        guard metalLibraryURL != nil else {
            return
        }
        resetPeakMemory()
    }
}
