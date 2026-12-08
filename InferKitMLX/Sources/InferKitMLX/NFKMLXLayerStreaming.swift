//
//  NFKMLXLayerStreaming.swift
//  InferKitMLX
//
//  Running a dense decoder larger than the working set one layer at a time: the layers that do not
//  fit stay in the release and are read in their turn on every pass, the next one read while the
//  current one computes.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN

/// One tensor of a streamed layer: its name inside the layer's module, where the release stores it, and
/// the shape the module holds it in, which has the stored element count.
struct NFKMLXStreamedTensor {
    let name: String
    let file: Int
    let entry: NFKMLXSafetensorsEntry
    let dtype: DType
    let shape: [Int]
}

/// A tensor read out of the release into memory of its own, before MLX wraps it.
private struct NFKMLXStreamedBuffer {
    let name: String
    let pointer: UnsafeMutableRawPointer
    let shape: [Int]
    let dtype: DType
}

/// One layer's read, finished or still running on the reader.
private final class NFKMLXPendingLayer: @unchecked Sendable {
    private let done = DispatchSemaphore(value: 0)
    private var buffers = [NFKMLXStreamedBuffer]()
    private var failure: Error?

    func finish(_ buffers: [NFKMLXStreamedBuffer]) {
        self.buffers = buffers
        done.signal()
    }

    func fail(_ error: Error) {
        failure = error
        done.signal()
    }

    /// The read's buffers once it finishes; the caller owns them from here.
    func wait() throws -> [NFKMLXStreamedBuffer] {
        done.wait()
        if let failure { throw failure }
        return buffers
    }
}

/// The decoder layers of a release left on disk and read in their turn.
///
/// @discussion A dense decoder computes every layer on every token, so a release larger than the
/// working set has nothing to leave behind the way a mixture leaves its routed experts. What it can do
/// is hold one layer at a time. The stream holds the layers that fit and reads each of the rest from
/// the release when the pass reaches it, then lets it go once the layer's output is evaluated.
///
/// - The read bypasses the file cache (`F_NOCACHE`). Every streamed layer is read again on the next
///   pass, and on a machine that cannot hold the release the cache cannot either, so caching the
///   reads only evicts what other programs hold.
/// - macOS bypasses the cache only for a read whose file offset is page-aligned, and a release stores
///   its tensors at arbitrary offsets. Each tensor is therefore read as the page-aligned range around
///   it, in one `pread` into page-aligned memory of its own, and moved down to the start of that
///   memory, which MLX wraps without copying where Metal accepts the allocation and copies once where
///   it does not.
/// - The next streamed layer is read on a background queue while the current one computes, so a pass
///   holds at most two streamed layers. Reading is cyclic: after the last streamed layer the first is
///   read, ready for the next pass.
///
/// A layer streams with the values a resident load gives it: the same stored tensors, widened to
/// float32 by the same exact conversion at `.float32` precision, or converted to the element type a
/// resident load converts them to. A streamed pass therefore computes what a resident one does, read
/// for read.
///
/// Introduced in InferKit 0.4.0.
public final class NFKMLXLayerStream: @unchecked Sendable {
    private let files: [URL]
    private let descriptors: [Int32]
    /// Each file's length, which an aligned read stops at.
    private let lengths: [Int]
    private let tensors: [Int: [NFKMLXStreamedTensor]]
    /// The streamed layer indices, ascending, the order a pass reads them in.
    public let layers: [Int]
    private let precision: NFKMLXWeightPrecision
    private let conversion: DType?
    private let reader = DispatchQueue(label: "inferkit.mlx.layer-stream", qos: .userInitiated)
    private let lock = NSLock()
    private var pending = [Int: NFKMLXPendingLayer]()
    private var failure: Error?
    private var placeholders = [Int: [(String, MLXArray)]]()
    /// Each streamed layer's module path, ending in a dot, from the root of the network whose layers the
    /// stream was vacated from.
    private(set) var layerPaths = [Int: String]()
    private var readBytes = 0
    private var readSeconds = 0.0

    /// Whether the last streamed layer's turn starts reading the first, ready for the next pass; true by
    /// default. A network that runs once per use, such as a text encoder in a staged pipeline, sets it
    /// false and calls ``prime()`` as each pass starts, so between passes the stream holds no layer.
    var readsAheadAcrossPasses = true

    /// Opens the release's weight files for the tensors of `layers`.
    ///
    /// - Parameters:
    ///   - files: the release's weight files.
    ///   - tensors: each streamed layer's tensors, named as the layer's module names its parameters.
    ///   - precision: `.float32` widens a 16-bit tensor as it is installed; `.checkpoint` keeps it.
    ///   - conversion: the element type every floating tensor takes as it is installed, in place of
    ///     what `precision` says; a bfloat16 load of a float32 release passes `.bfloat16`.
    init(files: [URL], tensors: [Int: [NFKMLXStreamedTensor]], precision: NFKMLXWeightPrecision,
         converting conversion: DType? = nil) throws {
        var descriptors = [Int32]()
        var lengths = [Int]()
        for url in files {
            let descriptor = Darwin.open(url.path, O_RDONLY)
            guard descriptor >= 0 else {
                descriptors.forEach { close($0) }
                throw NFKMLXError.unsupportedConfiguration(
                    "\(url.lastPathComponent) cannot be opened for streaming: \(String(cString: strerror(errno)))")
            }
            _ = fcntl(descriptor, F_NOCACHE, 1)
            descriptors.append(descriptor)
            var status = stat()
            lengths.append(fstat(descriptor, &status) == 0 ? Int(status.st_size) : Int.max)
        }
        self.files = files
        self.descriptors = descriptors
        self.lengths = lengths
        self.tensors = tensors
        self.layers = tensors.keys.sorted()
        self.precision = precision
        self.conversion = conversion
    }

    deinit {
        for layer in pending.values {
            (try? layer.wait())?.forEach { free($0.pointer) }
        }
        descriptors.forEach { close($0) }
    }

    /// Whether layer `index` is streamed rather than held.
    public func streams(_ index: Int) -> Bool { tensors[index] != nil }

    /// The shape layer `index`'s tensor `name` takes when it is installed, or nil where the stream does not
    /// read it.
    func shape(ofLayer index: Int, tensor name: String) -> [Int]? {
        tensors[index]?.first { $0.name == name }?.shape
    }

    /// The shape and element type the parameter at `path` takes when it is installed, `path` naming it from the
    /// root of the network the stream's layers were vacated from; nil where the stream does not read it.
    func installed(parameterAt path: String) -> (shape: [Int], dtype: DType)? {
        for (index, prefix) in layerPaths where path.hasPrefix(prefix) {
            let name = String(path.dropFirst(prefix.count))
            guard let tensor = tensors[index]?.first(where: { $0.name == name }) else { continue }
            return (tensor.shape, installedType(of: tensor.dtype))
        }
        return nil
    }

    /// The element type a tensor stored as `stored` is installed at.
    private func installedType(of stored: DType) -> DType {
        if let conversion, stored.isFloatingPoint {
            return conversion
        }
        return precision == .float32 && (stored == .float16 || stored == .bfloat16) ? .float32 : stored
    }

    /// The bytes one pass reads: every streamed layer's tensors as stored.
    public var bytesPerPass: Int {
        tensors.values.reduce(0) { total, layer in total + layer.reduce(0) { $0 + $1.entry.byteCount } }
    }

    /// The bytes read from the release so far, and the seconds the reader spent reading them.
    public var readStatistics: (bytes: Int, seconds: Double) {
        lock.lock(); defer { lock.unlock() }
        return (readBytes, readSeconds)
    }

    /// The first read that failed, or nil while every read has succeeded. A layer whose read failed is
    /// skipped, so a pass that meets a failure computes nothing meaningful; a caller that can throw
    /// checks this after each pass.
    public var readFailure: Error? {
        lock.lock(); defer { lock.unlock() }
        return failure
    }

    /// Forgets the recorded read failure and every read still held, so the next pass reads each streamed
    /// layer again. The reads already queued finish on the reader before their memory is freed.
    func clearFailure() {
        lock.lock()
        let dropped = Array(pending.values)
        pending.removeAll()
        failure = nil
        lock.unlock()
        reader.async {
            for layer in dropped {
                (try? layer.wait())?.forEach { free($0.pointer) }
            }
        }
    }

    /// Starts reading the first streamed layer, so it is ready when a pass first reaches it.
    func prime() {
        guard let first = layers.first else { return }
        schedule(first)
    }

    /// Fills `module` with layer `index`'s weights for its turn, and starts reading the next streamed
    /// layer. Returns false, recording ``readFailure``, when the read failed and the layer must be
    /// skipped.
    func install(_ index: Int, into module: Module) -> Bool {
        let layer = schedule(index)
        lock.lock()
        pending[index] = nil
        lock.unlock()
        if let position = layers.firstIndex(of: index), readsAheadAcrossPasses || position + 1 < layers.count {
            schedule(layers[(position + 1) % layers.count])
        }
        do {
            let arrays = try layer.wait().map { buffer -> (String, MLXArray) in
                let array = MLXArray(rawPointer: buffer.pointer, buffer.shape, dtype: buffer.dtype) {
                    free(buffer.pointer)
                }
                let type = installedType(of: buffer.dtype)
                return (buffer.name, type == buffer.dtype ? array : array.asType(type))
            }
            try NFKMLXWeights.apply(arrays, to: module, strict: false)
            NFKMLXAdapterLayers.followWeights(in: module)
            return true
        } catch {
            lock.lock()
            if failure == nil { failure = error }
            lock.unlock()
            return false
        }
    }

    /// Lets layer `index`'s weights go once `outputs` (the layer's result, and whatever state it wrote)
    /// are evaluated, so nothing the pass keeps still refers to them.
    func release(_ index: Int, from module: Module, after outputs: [MLXArray]) {
        eval(outputs)
        module.update(parameters: ModuleParameters.unflattened(empty(index, module: module)))
        NFKMLXAdapterLayers.followWeights(in: module)
    }

    /// Replaces a freshly built layer's parameters the release holds with empty placeholders, so the
    /// random weights its initializer described are dropped before anything evaluates them, and returns
    /// those placeholders. A parameter the release does not hold (an adapter's) stays resident, and so do the
    /// detours of held adapters, which are no parameters.
    @discardableResult
    func vacate(_ index: Int, module: Module) -> [(String, MLXArray)] {
        let placeholders = empty(index, module: module)
        module.update(parameters: ModuleParameters.unflattened(placeholders))
        NFKMLXAdapterLayers.followWeights(in: module)
        return placeholders
    }

    /// An empty placeholder for each of layer `index`'s parameters the release holds.
    private func empty(_ index: Int, module: Module) -> [(String, MLXArray)] {
        if let cached = placeholders[index] {
            return cached
        }
        let streamed = Set((tensors[index] ?? []).map(\.name))
        let empty = module.parameters().flattened().compactMap { name, _ in
            streamed.contains(name) ? (name, MLXArray.zeros([0])) : nil
        }
        placeholders[index] = empty
        return empty
    }

    /// The read of layer `index`, started now unless it is already running.
    @discardableResult
    private func schedule(_ index: Int) -> NFKMLXPendingLayer {
        lock.lock()
        if let running = pending[index] {
            lock.unlock()
            return running
        }
        let layer = NFKMLXPendingLayer()
        pending[index] = layer
        lock.unlock()
        let parts = tensors[index] ?? []
        reader.async { [descriptors, lengths, files] in
            let start = Date()
            var buffers = [NFKMLXStreamedBuffer]()
            do {
                for part in parts {
                    buffers.append(try Self.read(part, descriptor: descriptors[part.file], length: lengths[part.file],
                                                 url: files[part.file]))
                }
            } catch {
                buffers.forEach { free($0.pointer) }
                layer.fail(error)
                return
            }
            let seconds = Date().timeIntervalSince(start)
            self.lock.lock()
            self.readBytes += parts.reduce(0) { $0 + $1.entry.byteCount }
            self.readSeconds += seconds
            self.lock.unlock()
            layer.finish(buffers)
        }
        return layer
    }

    /// One tensor read into page-aligned memory the caller frees: the page-aligned range of the file
    /// around it, stopping at the file's `length`, then moved down to the start of the memory.
    private static func read(_ tensor: NFKMLXStreamedTensor, descriptor: Int32, length: Int,
                             url: URL) throws -> NFKMLXStreamedBuffer {
        let count = tensor.entry.byteCount
        let page = Int(getpagesize())
        let first = tensor.entry.start / page * page
        let lead = tensor.entry.start - first
        let span = Swift.min((tensor.entry.start + count + page - 1) / page * page, length) - first
        var pointer: UnsafeMutableRawPointer?
        guard posix_memalign(&pointer, page, Swift.max(page, (span + page - 1) / page * page)) == 0, let pointer else {
            throw NFKMLXError.unsupportedConfiguration("no memory for \(tensor.name), \(count) bytes")
        }
        var done = 0
        while done < span {
            // Darwin refuses a read longer than INT_MAX bytes, so a larger tensor reads in parts; each
            // part is a whole number of pages, so every part's offset stays aligned.
            let got = pread(descriptor, pointer + done, Swift.min(span - done, 1 << 30), off_t(first + done))
            if got < 0, errno == EINTR { continue }
            guard got > 0 else {
                free(pointer)
                let reason = got < 0 ? String(cString: strerror(errno)) : "the file ends early"
                throw NFKMLXError.unsupportedConfiguration(
                    "\(url.lastPathComponent): reading \(tensor.name) failed: \(reason)")
            }
            done += got
        }
        guard done >= lead + count else {
            free(pointer)
            throw NFKMLXError.unsupportedConfiguration("\(url.lastPathComponent): reading \(tensor.name) failed: the file ends early")
        }
        if lead > 0 {
            memmove(pointer, pointer + lead, count)
        }
        return NFKMLXStreamedBuffer(name: tensor.name, pointer: pointer, shape: tensor.shape, dtype: tensor.dtype)
    }
}

extension NFKMLXLayerStream {

    /// Layer `index`'s output from `forward` under `stream`, the layer's weights read in first and let go
    /// after where it streams; nil where the pass skips it. `kept` names what the layer wrote beside its
    /// output, such as its cache rows or the keys and values a later layer shares, evaluated with the
    /// output before the weights go.
    ///
    /// @discussion From the first failed read on, every layer, held or streamed, is skipped until
    /// ``clearFailure()``: a layer computed after a skipped one would write state the skipped layer has
    /// not, and a later pass's mask would no longer fit every layer's keys.
    static func run<Output>(_ stream: NFKMLXLayerStream?, layer: Module, index: Int, _ forward: () -> Output,
                            keeping kept: (Output) -> [MLXArray]) -> Output? {
        guard let stream else {
            return forward()
        }
        guard stream.readFailure == nil else {
            return nil
        }
        guard stream.streams(index) else {
            return forward()
        }
        guard stream.install(index, into: layer) else {
            return nil
        }
        let output = forward()
        stream.release(index, from: layer, after: kept(output))
        return output
    }

    /// A stream over the layers of a release directory that `layerOf` names, keeping only `streamed`.
    ///
    /// - Parameters:
    ///   - directory: the release, single-file or sharded.
    ///   - streamed: the layer indices to stream.
    ///   - conversion: as ``init(files:tensors:precision:converting:)``.
    ///   - layerOf: a checkpoint key's layer index and its name inside the layer's module, or nil for a
    ///     key outside the repeated layers.
    ///   - shaping: the shape a tensor, by its name inside the layer, takes from its stored shape, for a
    ///     module that holds it with its unit axes dropped; the stored shape by default.
    static func streaming(directory: URL, layers streamed: Set<Int>, precision: NFKMLXWeightPrecision,
                          converting conversion: DType? = nil,
                          layerOf: (String) -> (layer: Int, name: String)?,
                          shaping: (String, [Int]) -> [Int] = { $1 }) throws -> NFKMLXLayerStream {
        let files = try NFKMLXReleaseWeights.files(inDirectory: directory)
        var tensors = [Int: [NFKMLXStreamedTensor]]()
        for (fileIndex, url) in files.enumerated() {
            for (key, entry) in try NFKMLXSafetensors.entries(inFile: url) {
                guard let (layer, name) = layerOf(key), streamed.contains(layer) else { continue }
                guard let dtype = NFKMLXSafetensors.dtype(entry.dtype),
                      entry.byteCount == entry.shape.reduce(dtype.size, *) else {
                    throw NFKMLXError.unsupportedConfiguration(
                        "\(url.lastPathComponent) stores \(key) as \(entry.dtype), which a stream cannot read")
                }
                let shape = shaping(name, entry.shape)
                guard shape.reduce(1, *) == entry.shape.reduce(1, *) else {
                    throw NFKMLXError.unsupportedConfiguration(
                        "\(key) is stored \(entry.shape), which does not hold the \(shape) its layer reads")
                }
                tensors[layer, default: []].append(
                    NFKMLXStreamedTensor(name: name, file: fileIndex, entry: entry, dtype: dtype, shape: shape))
            }
        }
        for layer in streamed where tensors[layer] == nil {
            throw NFKMLXError.unsupportedConfiguration("\(directory.lastPathComponent) holds no tensors for layer \(layer)")
        }
        // A layer's tensors are read in file order, so a pass sweeps each shard forward.
        for layer in tensors.keys {
            tensors[layer]?.sort { ($0.file, $0.entry.start) < ($1.file, $1.entry.start) }
        }
        return try NFKMLXLayerStream(files: files, tensors: tensors, precision: precision, converting: conversion)
    }

    /// The layer a key of the form `<prefix>layers.<n>.<rest>` belongs to, after `decoderName` strips
    /// the release's prefix.
    static func layer(ofDecoderName name: String, layersKey: String = "layers") -> (layer: Int, name: String)? {
        let prefix = layersKey + "."
        guard name.hasPrefix(prefix) else { return nil }
        let rest = name.dropFirst(prefix.count)
        guard let dot = rest.firstIndex(of: "."), let index = Int(rest[..<dot]) else { return nil }
        return (index, String(rest[rest.index(after: dot)...]))
    }

    /// One stage's footprint read from a release's shard headers, at the bytes `precision` holds each
    /// tensor in, or `conversion` holds each floating tensor in where it is given: a tensor `layerOf`
    /// places in a repeated layer counts toward that layer, and every other tensor `includes` keeps
    /// counts once.
    static func footprint(directory: URL, precision: NFKMLXWeightPrecision, converting conversion: DType? = nil,
                          includes: (String) -> Bool, layerOf: (String) -> Int?) throws -> NFKMLXStageFootprint {
        var layers = [Int: Int]()
        var fixed = 0
        for url in try NFKMLXReleaseWeights.files(inDirectory: directory) {
            for (key, entry) in try NFKMLXSafetensors.entries(inFile: url) where includes(key) {
                let stored = NFKMLXSafetensors.dtype(entry.dtype)
                let bytes = conversion.flatMap { target in
                    stored.flatMap { $0.isFloatingPoint ? entry.byteCount / $0.size * target.size : nil }
                } ?? NFKMLXExpertInventory.residentBytes(entry, precision: precision)
                if let layer = layerOf(key) {
                    layers[layer, default: 0] += bytes
                } else {
                    fixed += bytes
                }
            }
        }
        let layerBytes = (0 ..< (layers.keys.max().map { $0 + 1 } ?? 0)).map { layers[$0] ?? 0 }
        return NFKMLXStageFootprint(bytes: fixed + layerBytes.reduce(0, +), layerBytes: layerBytes)
    }

    /// The layers of a one-stage model a load leaves in the release under `residency`; empty where it
    /// holds them all.
    ///
    /// @discussion `.automatic` holds the stage whole where `fitsWhole`, the check every resident load
    /// makes, passes, so a release that loaded before loads the same way, and plans a stream only where
    /// that check fails. With a ``NFKMLXResidencyBudget/loadOverhead`` it plans first, and streams where
    /// the stage and the overhead do not fit whole. `.streamed` always plans. Every other residency holds the stage whole, and the
    /// check refuses a release that does not fit. The plan holds the first layers that fit `budget`
    /// beside everything else and streams the rest.
    static func plannedLayers(residency: NFKMLXResidency, budget: Int, footprint: () throws -> NFKMLXStageFootprint,
                              fitsWhole: () throws -> Void) throws -> Set<Int> {
        switch residency {
        case .automatic where NFKMLXResidencyBudget.loadOverhead == 0 && (try? fitsWhole()) != nil,
             .resident, .staged, .paged:
            try fitsWhole()
            return []
        case .automatic, .streamed:
            let stage = try footprint()
            let plan = try NFKMLXResidencyBudget.plan([stage], residency: residency, budget: budget)
            guard plan.streams(0) else {
                try fitsWhole()
                return []
            }
            return Set(plan.heldLayers(0, of: stage).upperBound ..< stage.layerBytes.count)
        }
    }

    /// Leaves the `streamed` layers of `layers` in the release at `directory`, read in their turn on
    /// every pass, and returns the stream with the empty placeholders those layers hold between turns,
    /// each named `prefix` + its index + its name inside the layer, for a strict apply of the held
    /// weights to include. Call it before anything evaluates the layers, so the random weights the
    /// streamed ones were built with are never materialized.
    static func vacating(_ streamed: Set<Int>, of layers: [Module], prefix: String, directory: URL,
                         precision: NFKMLXWeightPrecision, converting conversion: DType? = nil,
                         layerOf: (String) -> (layer: Int, name: String)?,
                         shaping: (String, [Int]) -> [Int] = { $1 }) throws
        -> (stream: NFKMLXLayerStream, placeholders: [(String, MLXArray)])? {
        try vacating(streamed, of: layers, keyPrefix: { "\(prefix)\($0)." }, directory: directory, precision: precision,
                     converting: conversion, layerOf: layerOf, shaping: shaping)
    }

    /// ``vacating(_:of:prefix:directory:precision:converting:layerOf:shaping:)`` for layers that span
    /// more than one stack, such as FLUX.1's double and single blocks under one index: each placeholder
    /// is named `keyPrefix` of its layer index followed by its name inside the layer.
    static func vacating(_ streamed: Set<Int>, of layers: [Module], keyPrefix: (Int) -> String, directory: URL,
                         precision: NFKMLXWeightPrecision, converting conversion: DType? = nil,
                         layerOf: (String) -> (layer: Int, name: String)?,
                         shaping: (String, [Int]) -> [Int] = { $1 }) throws
        -> (stream: NFKMLXLayerStream, placeholders: [(String, MLXArray)])? {
        guard !streamed.isEmpty else { return nil }
        let stream = try streaming(directory: directory, layers: streamed, precision: precision,
                                   converting: conversion, layerOf: layerOf, shaping: shaping)
        var placeholders = [(String, MLXArray)]()
        for index in streamed.sorted() {
            stream.layerPaths[index] = keyPrefix(index)
            placeholders += stream.vacate(index, module: layers[index]).map { (keyPrefix(index) + $0, $1) }
        }
        return (stream, placeholders)
    }
}
