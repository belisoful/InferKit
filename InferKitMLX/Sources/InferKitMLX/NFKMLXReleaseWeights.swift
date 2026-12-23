//
//  NFKMLXReleaseWeights.swift
//  InferKitMLX
//
//  Reading a downloaded release's weights, whether they sit in one file or across a shard index.
//  Every decoder family needs this, and each had written its own — which is how one of them came to
//  have no sharded path at all.
//
//  Introduced in InferKit 0.1.0.
//

import Foundation
import MLX

/// Reads a release's weights, whether they sit in one `model.safetensors` or across a shard index.
///
/// @discussion Every release above the smallest size splits its weights across files with a
/// `model.safetensors.index.json` naming which shard holds each tensor, so a loader reading only
/// `model.safetensors` covers one size and nothing else. A shard is read ONCE, not once per tensor:
/// the index names the same file for many.
enum NFKMLXReleaseWeights {

    /// The arrays a release holds, ready for `NFKMLXWeights.apply`.
    ///
    /// - Parameters:
    ///   - directory: the downloaded release directory.
    ///   - precision: `.checkpoint` keeps the stored element type, which halves the memory a
    ///     half-precision release needs and costs accuracy; anything else converts every floating
    ///     tensor to float32. An integer tensor stays as stored at every precision: gpt-oss's MXFP4
    ///     experts are packed bytes, and a byte cast to float is a different value.
    ///   - remap: the module key a checkpoint key maps to, or nil to skip that tensor. A multimodal
    ///     release carries towers this decoder does not implement, and skipping them is what lets the
    ///     apply stay strict.
    static func arrays(inDirectory directory: URL,
                       precision: NFKMLXWeightPrecision = .float32,
                       remap: (String) -> String? = { $0 }) throws -> [(String, MLXArray)] {
        var merged = [(String, MLXArray)]()
        for url in try files(inDirectory: directory) {
            let checkpoint = try NFKMLXWeights.loadCheckpoint(url: url)
            for (key, value) in checkpoint.arrays {
                guard let name = remap(key) else { continue }
                merged.append((name, precision == .checkpoint || !value.dtype.isFloatingPoint ? value : value.asType(.float32)))
            }
        }
        return merged
    }

    /// The arrays a release holds, read from disk and converted before they are returned, in groups of
    /// about 256 MB, where ``arrays(inDirectory:precision:remap:)`` leaves both to the model's first
    /// evaluation.
    ///
    /// @discussion MLX reads a file only on the CPU, and a GPU operation evaluated together with the
    /// read it consumes waits for that read inside its command buffer. A release left to a model's first
    /// evaluation holds its reads and conversions together: Gemma 4 E2B at float32 peaks at 23.6 GB that
    /// way and at 15.4 GB here. Each group is read in one evaluation and converted on the default device
    /// in the next, so no command buffer waits on a file. On the GPU the conversion runs 3 to 16 times
    /// faster and gives the CPU's bits for every value except a NaN, which stays a NaN but can change
    /// sign and payload. `transform` reshapes one tensor at its stored type before the conversion, or
    /// drops it by returning nil. A reshaping that spans tensors (stacking experts, folding an adapter
    /// into its base) stays with the lazy reader, where each original is read only as its result is
    /// formed.
    ///
    /// - Parameters:
    ///   - precision: as ``arrays(inDirectory:precision:remap:)``.
    ///   - remap: as ``arrays(inDirectory:precision:remap:)``.
    ///   - transform: the tensor a remapped one becomes, in the stored element type, or nil to drop it.
    ///   - expand: the tensors a converted one becomes, evaluated with its group, such as a weight packed
    ///     into its quantized words, scales, and biases (``NFKMLXReadQuantization``), so the converted
    ///     tensor is never held beside the rest of the release.
    static func materializedArrays(inDirectory directory: URL, precision: NFKMLXWeightPrecision = .float32,
                                   remap: (String) -> String? = { $0 },
                                   transform: (String, MLXArray) -> (String, MLXArray)? = { ($0, $1) },
                                   expand: (String, MLXArray) -> [(String, MLXArray)] = { [($0, $1)] })
        throws -> [(String, MLXArray)] {
        var merged = [(String, MLXArray)]()
        for url in try files(inDirectory: directory) {
            var stored = try NFKMLXWeights.loadCheckpoint(url: url).arrays
            var read = [(String, MLXArray)](), groupBytes = 0
            func flush() {
                eval(read.map(\.1))
                let converted = read.compactMap { name, value in
                    transform(name, value).map { kept, shaped in
                        (kept, precision == .checkpoint || !shaped.dtype.isFloatingPoint ? shaped : shaped.asType(.float32))
                    }
                }.flatMap { expand($0.0, $0.1) }
                eval(converted.map(\.1))
                merged += converted
                read.removeAll()
                groupBytes = 0
            }
            for key in stored.keys.sorted() {
                guard let value = stored.removeValue(forKey: key), let name = remap(key) else { continue }
                read.append((name, value))
                groupBytes += value.nbytes
                if groupBytes >= 256 << 20 {
                    flush()
                }
            }
            flush()
        }
        return merged
    }

    /// The arrays a release holds with every floating tensor converted to `dtype`, evaluated in groups
    /// as they are read.
    ///
    /// @discussion A float32 release held at a 16-bit type loads this way so the stored copy never sits
    /// whole beside the converted one: each group of about 256 MB converts and evaluates before the next
    /// is read, and each stored array is dropped once converted.
    ///
    /// A group is read in one evaluation and converted on the default device in the next, so no command
    /// buffer waits on a file.
    static func arrays(inDirectory directory: URL, converting dtype: DType,
                       remap: (String) -> String? = { $0 }) throws -> [(String, MLXArray)] {
        var merged = [(String, MLXArray)]()
        for url in try files(inDirectory: directory) {
            var stored = try NFKMLXWeights.loadCheckpoint(url: url).arrays
            merged += converting(&stored, to: dtype, remap: remap)
        }
        return merged
    }

    /// A checkpoint file's arrays with every floating tensor converted to `dtype`, read and converted in
    /// groups as ``converting(_:to:remap:)`` does, and whether its 4-D weights need the model's transpose.
    static func convertedCheckpoint(url: URL, to dtype: DType) throws
        -> (arrays: [(String, MLXArray)], needsConvTranspose: Bool) {
        // `stored` alone holds the read arrays, so each stored tensor is freed once it converts.
        var stored: [String: MLXArray]
        let needsConvTranspose: Bool
        do {
            let checkpoint = try NFKMLXWeights.loadCheckpoint(url: url)
            stored = checkpoint.arrays
            needsConvTranspose = checkpoint.needsConvTranspose
        }
        return (converting(&stored, to: dtype), needsConvTranspose)
    }

    /// `stored`'s arrays with every floating tensor converted to `dtype`, read and converted in groups of
    /// about 256 MB, each stored array dropped from `stored` once converted, so the stored copy never sits
    /// whole beside the converted one.
    static func converting(_ stored: inout [String: MLXArray], to dtype: DType,
                           remap: (String) -> String? = { $0 }) -> [(String, MLXArray)] {
        var merged = [(String, MLXArray)]()
        var read = [MLXArray](), group = [MLXArray](), groupBytes = 0
        func flush() {
            eval(read)
            eval(group)
            read.removeAll()
            group.removeAll()
            groupBytes = 0
        }
        for key in stored.keys.sorted() {
            guard let value = stored.removeValue(forKey: key), let name = remap(key) else { continue }
            let converted = value.dtype.isFloatingPoint ? value.asType(dtype) : value
            merged.append((name, converted))
            read.append(value)
            group.append(converted)
            groupBytes += value.nbytes
            if groupBytes >= 256 << 20 {
                flush()
            }
        }
        flush()
        return merged
    }

    /// Whether a release's convolution weights are in PyTorch's layout and need the model's transpose:
    /// false for a directory whose weights ``NFKMLXWeights/save(_:extraArrays:to:)`` wrote. The readers
    /// above return arrays alone, so a loader that transposes asks here first. Only headers are read.
    ///
    /// - Throws: `NFKMLXError.malformedCheckpoint` for shards that record different layouts.
    static func needsConvTranspose(inDirectory directory: URL) throws -> Bool {
        let layouts = Set(try files(inDirectory: directory).map {
            NFKMLXWeights.needsConvTranspose(metadata: try NFKMLXSafetensors.metadata(inFile: $0))
        })
        guard layouts.count < 2 else {
            throw NFKMLXError.malformedCheckpoint(
                "\(directory.lastPathComponent) mixes shards in the module's layout with shards in PyTorch's")
        }
        return layouts.first ?? true
    }

    /// The bytes a release's weight files occupy on disk, which is what they occupy resident once
    /// materialized at the stored element type.
    static func weightBytes(inDirectory directory: URL) throws -> Int {
        try files(inDirectory: directory).reduce(0) { total, url in
            let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int) ?? nil
            return total + (size ?? 0)
        }
    }

    /// Throws before any weight is materialized when the release cannot fit the memory budget, so a
    /// load that would kill the process becomes an error naming the shortfall.
    ///
    /// @discussion The stored bytes are the floor; a `.float32` load of a 16-bit release doubles them.
    /// `budget` defaults to Metal's recommended working set — what a resident model should be sized
    /// against — and `reserve` holds back room for activations and, for a generation model, the cache.
    /// The check is deliberately conservative: it is better to refuse a load that might have just fit
    /// than to let one that will not proceed to a process kill.
    static func verifyFits(inDirectory directory: URL,
                           precision: NFKMLXWeightPrecision = .float32,
                           budget: Int = NFKMLXGPU.recommendedWorkingSetSize,
                           reserve: Int = 0, packing: NFKMLXReadQuantization? = nil) throws {
        guard budget > 0 else { return }                        // an unknown machine does not gate a load
        let stored = try weightBytes(inDirectory: directory)
        var resident = precision == .checkpoint ? stored : stored * 2   // fp16/bf16 → fp32 doubles it
        if let packing {
            resident = max(0, resident - packing.unpackedBytes(at: precision) + packing.packedBytes(at: precision))
        }
        guard resident + reserve <= budget else {
            let gib = { (bytes: Int) in String(format: "%.1f", Double(bytes) / 1_073_741_824) }
            throw NFKMLXError.unsupportedConfiguration(
                "\(directory.lastPathComponent) needs about \(gib(resident)) GiB resident"
                + (reserve > 0 ? " plus \(gib(reserve)) GiB reserved" : "")
                + ", but the machine's working set is \(gib(budget)) GiB; "
                + "load at .checkpoint precision, quantize, or use a smaller size")
        }
    }

    /// The weight files a release directory holds, single or sharded. Transformers releases name
    /// them `model.safetensors`; diffusers components name them `diffusion_pytorch_model.safetensors`. A
    /// `.safetensors` file is its own weights, for a release that keeps several models side by side in one
    /// directory (Wan-Dancer's `global_model.safetensors` and `local_model.safetensors`).
    static func files(inDirectory directory: URL) throws -> [URL] {
        if directory.pathExtension == "safetensors" { return [directory] }
        for base in ["model", "diffusion_pytorch_model"] {
            let single = directory.appendingPathComponent("\(base).safetensors")
            if FileManager.default.fileExists(atPath: single.path) { return [single] }

            let indexURL = directory.appendingPathComponent("\(base).safetensors.index.json")
            if let data = try? Data(contentsOf: indexURL),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
               let weightMap = json["weight_map"] as? [String: String] {
                return Set(weightMap.values).sorted().map { directory.appendingPathComponent($0) }
            }
        }
        throw NFKMLXError.unsupportedConfiguration(
            "\(directory.lastPathComponent) holds neither model.safetensors nor a shard index")
    }
}
