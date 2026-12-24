//
//  NFKMLXWeights.swift
//  InferKitMLX
//
//  Applying a checkpoint to a module, with key-coverage verification.
//
//  MLX's `update(parameters:)` silently ignores keys it does not recognize: a checkpoint whose names do
//  not match the module leaves those parameters at their random initialization. The model still loads,
//  still runs, and produces confident-looking garbage — the failure mode that made a real U²-Net
//  checkpoint output noise (the module named its convolutions `conv`/`bn` where the reference uses
//  `conv_s1`/`bn_s1`). Verifying coverage turns that silent corruption into an immediate, specific error.
//

import Foundation
import MLX
import MLXNN

/// The precision a released checkpoint loads at.
///
/// MLX's `update(parameters:)` adopts a checkpoint's element type along with its values, so a
/// half-precision release silently turns a float32 module into a half-precision one.
@objc(NFKMLXWeightPrecision)
public enum NFKMLXWeightPrecision: Int, Sendable {
    /// Convert a half-precision checkpoint to the module's own float32. The model computes as it was
    /// built, which is what a measured parity number then describes.
    case float32
    /// Adopt the file's element type. A half-precision release runs at half precision: half the
    /// memory and faster, at three or four decimal digits rather than seven.
    case checkpoint
}

/// Runtime MLX quantization: packs a module's `Linear` layers, a mixture's stacked experts, and
/// optionally its `Embedding` layers into affine groups of 2, 3, 4, 5, 6, or 8 bits.
///
/// A layer quantizes only when its input width divides the group size; everything else (convolutions,
/// norms, the Snake alphas) computes as built. The replacement works because `QuantizedLinear`
/// subclasses `Linear`, which every module here stores behind `@ModuleInfo`, so it is assignable to
/// the property it replaces. The same subclassing is why the filter must exclude layers that are
/// already quantized, and why ``NFKMLXLoRA`` refuses a quantized layer rather than adapting one.
///
/// This is the step that follows a merged low-rank fine-tune: merge at float precision, then quantize.
/// The other order rounds the training away, because requantizing a weight plus a small delta snaps
/// back to the value it started from.
public enum NFKMLXQuantization {

    /// Replaces the module's eligible `Linear` layers with `QuantizedLinear` at the given geometry,
    /// and its `Embedding` layers with `QuantizedEmbedding` when `includeEmbeddings` is set. On a
    /// loaded module this quantizes the VALUES; on a freshly built one it shapes the structure a
    /// quantized checkpoint then loads into.
    ///
    /// `includeEmbeddings` is off by default because a TIED model reuses its input embedding as the
    /// output projection, so quantizing it quantizes the logit head too — a cost that has to be
    /// measured per model rather than assumed free. It is safe to enable for an untied model, whose
    /// embedding is a lookup table separate from `lm_head`.
    ///
    /// Each layer is replaced through the module that owns it. MLX's own `quantize(model:)` updates
    /// the root with every replaced path at once, which rebuilds a module array from the entries
    /// named: a skipped layer at an array's end drops the tail, and one at its start aborts.
    ///
    /// The quantized arrays are lazy over the weights they replace, and this method does not evaluate
    /// them: on a freshly built module that would materialize random initial weights for nothing. On
    /// a loaded module the caller evaluates it (`eval(module)`) before running it, and where memory
    /// matters then calls `NFKMLXGPU.clearCache()`. Until the evaluation the replaced weights stay
    /// alive beside the quantized ones; the first forward pass frees them into MLX's buffer cache,
    /// where they stay until cleared. A bfloat16 TranslateGemma 4B quantized to 4 bits and run
    /// without these steps holds about 7 GB of freed bfloat16 weights in that cache. Clearing the
    /// cache before the evaluation frees nothing, because the weights are still referenced.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when an eligible layer sits directly in an
    ///   array nested inside another, which MLX cannot update in place.
    public static func quantize(module: Module, bits: Int = 4, groupSize: Int = 64,
                                includeEmbeddings: Bool = false) throws {
        let replacements = module.leafModules().flattened().compactMap { path, layer -> (String, Module)? in
            guard isEligible(layer, groupSize: groupSize, includeEmbeddings: includeEmbeddings) else {
                return nil
            }
            // A mixture's stacked expert weights are not a `Linear`, so MLX's own quantizer does not
            // know them; everything else takes the standard path.
            if let experts = layer as? NFKLMSwitchLinear {
                return (path, experts.quantized(groupSize: groupSize, bits: bits))
            }
            return quantizeSingle(layer: layer, groupSize: groupSize, bits: bits, mode: .affine)
                .map { (path, $0) }
        }
        try NFKMLXModuleReplacement.place(replacements, in: module)
    }

    private static func isEligible(_ layer: Module, groupSize: Int, includeEmbeddings: Bool) -> Bool {
        if let linear = layer as? Linear, !(linear is QuantizedLinear) {
            return linear.weight.shape[1] % groupSize == 0
        }
        if let experts = layer as? NFKLMSwitchLinear, !(experts is NFKLMQuantizedSwitchLinear) {
            return experts.inputSize % groupSize == 0
        }
        if includeEmbeddings, let embedding = layer as? Embedding, !(embedding is QuantizedEmbedding) {
            return embedding.weight.shape[1] % groupSize == 0
        }
        return false
    }

    /// Applies a checkpoint's recorded quantization to a freshly built module, so the packed arrays
    /// land on matching structure. A nil quantization leaves the module as built.
    ///
    /// The metadata records one bits/groupSize, not which layer KINDS were quantized, so whether the
    /// embedding was packed is read from the checkpoint itself: a quantized embedding weight is stored
    /// as `uint32` where an unquantized one is a float. This keeps a checkpoint self-describing, so a
    /// file saved before embeddings were quantizable still loads.
    static func matchStructure(of checkpoint: NFKMLXWeights.Checkpoint, on module: Module) throws {
        // An MXFP4 record describes packed experts alone, which the language loader installs from the
        // arrays' own dtypes; there is no affine structure to rebuild for it.
        guard let quantization = checkpoint.quantization, quantization.mode == .affine else { return }
        let embeddingsPacked = module.leafModules().flattened().contains { path, layer in
            guard layer is Embedding, !(layer is QuantizedEmbedding) else { return false }
            return checkpoint.arrays[path + ".weight"]?.dtype == .uint32
        }
        try quantize(module: module, bits: quantization.bits, groupSize: quantization.groupSize,
                     includeEmbeddings: embeddingsPacked)
    }

    /// Shapes a freshly built module to a release that stores some of its layers packed (an mlx_lm
    /// quantized release): each `Linear`, `Embedding`, or expert linear whose `scales` the release
    /// carries becomes its quantized form at the geometry ``releaseLayerQuantization(of:packed:scales:hasBiases:inputSize:)``
    /// reads from those tensors, and every other layer stays as built.
    ///
    /// @discussion `entries` is keyed by the module's own parameter names. Which layers are packed is
    /// read from the tensors present, as mlx_lm decides it on load: a release's per-layer overrides
    /// (an 8-bit router beside 4-bit experts) need no reading of the config.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a packed tensor on a layer kind with no
    ///   packed form here, or a geometry no MLX quantization mode has.
    static func matchStructure(toRelease entries: [String: NFKMLXSafetensorsEntry], on module: Module) throws {
        let replacements = try module.leafModules().flattened().compactMap { path, layer -> (String, Module)? in
            guard let scales = entries[path + ".scales"], let packed = entries[path + ".weight"],
                  !(layer is Quantized) else { return nil }
            let inputSize: Int
            if let linear = layer as? Linear {
                inputSize = linear.weight.dim(1)
            } else if let embedding = layer as? Embedding {
                inputSize = embedding.weight.dim(1)
            } else if let experts = layer as? NFKLMSwitchLinear {
                inputSize = experts.inputSize
            } else {
                throw NFKMLXError.unsupportedConfiguration(
                    "\(path) is stored packed, but the module's \(type(of: layer)) has no packed form")
            }
            let quantization = try releaseLayerQuantization(of: path, packed: packed, scales: scales,
                                                            hasBiases: entries[path + ".biases"] != nil,
                                                            inputSize: inputSize)
            if let experts = layer as? NFKLMSwitchLinear {
                let packedExperts = NFKLMQuantizedSwitchLinear(
                    packed: MLXArray.zeros(packed.shape, dtype: .uint32),
                    scales: MLXArray.zeros(scales.shape, dtype: .float16),
                    biases: quantization.mode == .affine ? MLXArray.zeros(scales.shape, dtype: .float16) : nil,
                    groupSize: quantization.groupSize, bits: quantization.bits, mode: quantization.mode)
                // The placeholders take the release's shapes, so the strict apply that follows cannot
                // catch a release whose experts differ from the configuration; this does.
                guard Array(packed.shape.dropLast()) == [experts.expertCount, experts.outputSize] else {
                    throw NFKMLXError.unsupportedConfiguration(
                        "\(path) stores \(packed.shape.dropLast()) experts × outputs where the configuration "
                        + "builds [\(experts.expertCount), \(experts.outputSize)]")
                }
                return (path, packedExperts)
            }
            return quantizeSingle(layer: layer, groupSize: quantization.groupSize, bits: quantization.bits,
                                  mode: quantization.mode).map { (path, $0) }
        }
        try NFKMLXModuleReplacement.place(replacements, in: module)
    }

    /// The quantization one packed layer of a release is stored under, read from its tensors: the
    /// group size is the input width over the scales' last dimension, the bits are the packed words'
    /// last dimension times 32 over the input width, and the mode is affine where the layer carries
    /// `biases`, else the microscaled mode those widths and byte scales describe (MXFP4, MXFP8, NVFP4).
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for widths that do not divide, or a
    ///   combination no MLX mode stores.
    static func releaseLayerQuantization(of path: String, packed: NFKMLXSafetensorsEntry,
                                         scales: NFKMLXSafetensorsEntry, hasBiases: Bool,
                                         inputSize: Int) throws -> NFKMLXWeights.Quantization {
        guard packed.dtype == "U32", let words = packed.shape.last, let groups = scales.shape.last,
              groups > 0, inputSize % groups == 0, (words * 32) % inputSize == 0 else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(path)'s packed tensors (\(packed.dtype) \(packed.shape), scales \(scales.shape)) do not "
                + "divide its \(inputSize) inputs")
        }
        let groupSize = inputSize / groups
        let bits = words * 32 / inputSize
        if hasBiases {
            guard [2, 3, 4, 5, 6, 8].contains(bits), [32, 64, 128].contains(groupSize) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "\(path) is stored at \(bits) bits in groups of \(groupSize), which MLX's affine mode does not take")
            }
            return NFKMLXWeights.Quantization(bits: bits, groupSize: groupSize, mode: .affine)
        }
        switch (scales.dtype, bits, groupSize) {
        case ("U8", 4, 32): return NFKMLXWeights.Quantization(bits: 4, groupSize: 32, mode: .mxfp4)
        case ("U8", 8, 32): return NFKMLXWeights.Quantization(bits: 8, groupSize: 32, mode: .mxfp8)
        case ("U8", 4, 16): return NFKMLXWeights.Quantization(bits: 4, groupSize: 16, mode: .nvfp4)
        default:
            throw NFKMLXError.unsupportedConfiguration(
                "\(path) is stored at \(bits) bits in groups of \(groupSize) with \(scales.dtype) scales and no "
                + "biases, which no MLX quantization mode stores")
        }
    }

    /// What a release's `config.json` states about its quantization: nil for a release stored in
    /// floats, the default geometry for an mlx_lm quantized release (`quantization`, or a
    /// `quantization_config` with no `quant_method`), and MXFP4 for a release whose
    /// `quantization_config.quant_method` is `mxfp4` (gpt-oss as released).
    ///
    /// @discussion An mlx_lm release may override the default per layer; the loader reads each layer's
    /// geometry from its tensors, so the default here is what the release states, not a promise
    /// about every layer. Introduced in InferKit 0.4.0.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for any other `quant_method` (GPTQ, AWQ,
    ///   bitsandbytes, FP8, compressed tensors), whose packing this package does not read, and for an
    ///   mlx_lm mode MLX does not name.
    static func releaseQuantization(configJSON json: [String: Any]) throws -> NFKMLXWeights.Quantization? {
        let stated = (json["quantization"] as? [String: Any]) ?? (json["quantization_config"] as? [String: Any])
        guard let stated else {
            if let text = json["text_config"] as? [String: Any] {
                return try releaseQuantization(configJSON: text)
            }
            return nil
        }
        if let method = stated["quant_method"] as? String {
            guard method == "mxfp4" else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the release is quantized with \(method), whose packing this package does not read")
            }
            return NFKMLXLanguage.mxfp4Quantization
        }
        guard let bits = (stated["bits"] as? NSNumber)?.intValue,
              let groupSize = (stated["group_size"] as? NSNumber)?.intValue else {
            throw NFKMLXError.unsupportedConfiguration(
                "the release's quantization block names neither a quant_method nor mlx_lm's bits and group_size")
        }
        let modeName = (stated["mode"] as? String) ?? "affine"
        guard let mode = QuantizationMode(rawValue: modeName) else {
            throw NFKMLXError.unsupportedConfiguration("the release is quantized in mode \(modeName), which MLX does not name")
        }
        return NFKMLXWeights.Quantization(bits: bits, groupSize: groupSize, mode: mode)
    }
}

public enum NFKMLXWeights {

    /// Applies `precision` to already-remapped pairs, leaving integer tensors alone — an index cast to
    /// float is not a rounding error, it is a different value.
    public static func converted(_ mapped: [(String, MLXArray)],
                                 to precision: NFKMLXWeightPrecision) -> [(String, MLXArray)] {
        guard precision == .float32 else { return mapped }
        return mapped.map { name, value in
            (name, value.dtype == .float16 || value.dtype == .bfloat16 ? value.asType(.float32) : value)
        }
    }

    /// Metadata written by ``save(_:extraArrays:to:)`` to mark a checkpoint as already being in the module's layout.
    private static let layoutKey = "inferkit.layout"
    private static let mlxLayout = "mlx"
    /// Metadata naming the MLX affine quantization a checkpoint's packed weights were stored under,
    /// as "bits:groupSize". Written automatically when the saved module holds quantized layers.
    private static let quantizationKey = "inferkit.quantization"

    /// The MLX quantization a checkpoint was stored under.
    public struct Quantization: Sendable, Equatable {
        public let bits: Int
        public let groupSize: Int
        public let mode: QuantizationMode
        init(bits: Int, groupSize: Int, mode: QuantizationMode = .affine) {
            self.bits = bits
            self.groupSize = groupSize
            self.mode = mode
        }
    }

    /// A checkpoint's arrays together with the layout its convolution weights are stored in.
    public struct Checkpoint {
        public let arrays: [String: MLXArray]

        /// True for a converted PyTorch checkpoint, whose 4-D weights are `[out, in, kH, kW]` and need
        /// the model's transpose to MLX's `[out, kH, kW, in]`. False for a checkpoint written by
        /// ``NFKMLXWeights/save(_:extraArrays:to:)``, whose weights are already in the module's own layout.
        ///
        /// A model's `loadWeights` skips its transpose when this is false. Skipping rather than
        /// inverting is what keeps the round trip exact for the models whose transpose is not the
        /// common one: SAM's `up1`/`up2` use `transposed(1, 2, 3, 0)` and Whisper handles 3-D Conv1d,
        /// and a generic inverse would corrupt both.
        public let needsConvTranspose: Bool

        /// Non-nil for a checkpoint whose weights are MLX-quantized. A loader quantizes the module's
        /// structure to match BEFORE applying: a packed uint32 weight loaded into a plain `Linear`
        /// adopts the wrong shape and dtype silently, which is exactly the hazard the metadata
        /// exists to close.
        public let quantization: Quantization?

        /// True when the file was a raw PyTorch checkpoint read by `NFKMLXTorchFormat`. A model
        /// whose offline converter pre-permutes a tensor (a transposed-convolution axis swap) reads
        /// this to apply that permutation itself: the raw and converted files can carry identical
        /// key names, so the distinction cannot be recovered from the arrays.
        public let isNativeTorch: Bool

        init(arrays: [String: MLXArray], needsConvTranspose: Bool, quantization: Quantization?,
             isNativeTorch: Bool = false) {
            self.arrays = arrays
            self.needsConvTranspose = needsConvTranspose
            self.quantization = quantization
            self.isNativeTorch = isNativeTorch
        }
    }

    /// Reads a checkpoint and reports which layout its convolution weights are in.
    ///
    /// A model's `loadWeights` calls this in place of `loadArrays(url:)` so that both a converted
    /// PyTorch checkpoint and one written by ``save(_:extraArrays:to:)`` load correctly through the same path.
    ///
    /// The format is sniffed from the file's leading bytes rather than its extension: a raw PyTorch
    /// checkpoint (`.pth`, `.pt`, `.ckpt`, `.th`, or an HF `.bin`, which shares its extension with
    /// nothing that identifies it) routes through `NFKMLXTorchFormat` and reports PyTorch layout,
    /// so every model accepts one wherever it accepts a converted safetensors.
    ///
    /// - Throws: ``NFKMLXError/metalLibraryNotFound`` for a safetensors file in a process without MLX's Metal
    ///   library.
    public static func loadCheckpoint(url: URL) throws -> Checkpoint {
        NFKMLXFileReads.note(url)
        if NFKMLXTorchFormat.isTorchCheckpoint(try leadingBytes(of: url)) {
            let contents = try NFKMLXTorchFormat.read(url: url)
            return Checkpoint(arrays: try NFKMLXTorchFormat.arrays(from: contents),
                              needsConvTranspose: true, quantization: nil, isNativeTorch: true)
        }
        // MLX's reader opens a stream, which ends a process that has no Metal library.
        try NFKMLXGPU.requireMetalLibrary()
        let (arrays, metadata) = try loadArraysAndMetadata(url: url)
        var quantization: Quantization?
        if let recorded = metadata[quantizationKey] {
            let fields = recorded.split(separator: ":")
            let parts = fields.prefix(2).compactMap { Int($0) }
            let mode = fields.count > 2 ? QuantizationMode(rawValue: String(fields[2])) : .affine
            guard parts.count == 2, (2 ... 3).contains(fields.count), let mode else {
                throw NFKMLXError.unsupportedConfiguration(
                    "\(url.lastPathComponent) records quantization \"\(recorded)\", which is not "
                    + "the bits:groupSize[:mode] form this loader reads")
            }
            quantization = Quantization(bits: parts[0], groupSize: parts[1], mode: mode)
        }
        return Checkpoint(arrays: arrays, needsConvTranspose: needsConvTranspose(metadata: metadata),
                          quantization: quantization)
    }

    /// Whether a file with this safetensors metadata stores its convolution weights in PyTorch's layout.
    static func needsConvTranspose(metadata: [String: String]) -> Bool {
        metadata[layoutKey] != mlxLayout
    }

    /// Reads a checkpoint as ``loadCheckpoint(url:)`` does and evaluates the arrays `reading` keeps, in
    /// groups of about 256 MB, before returning.
    ///
    /// @discussion MLX reads a file only on the CPU, and a GPU operation evaluated together with the read
    /// it consumes waits for that read inside its command buffer. A checkpoint left lazy is read in the
    /// model's first evaluation, beside every cast and transpose built on it. Reading it here first
    /// leaves that evaluation no file to wait on. A loader that applies most of a file reads it this
    /// way. A loader that probes a few keys, takes one part of a shared file, or builds new tensors
    /// from many of its tensors keeps ``loadCheckpoint(url:)``, or names its part in `reading`; the
    /// arrays `reading` drops stay lazy and are read only if used. A raw PyTorch checkpoint is already
    /// in memory.
    ///
    /// Introduced in InferKit 0.4.0.
    public static func materializedCheckpoint(url: URL, reading: (String) -> Bool = { _ in true }) throws
        -> Checkpoint {
        let checkpoint = try loadCheckpoint(url: url)
        var group = [MLXArray](), groupBytes = 0
        for key in checkpoint.arrays.keys.sorted() where reading(key) {
            guard let value = checkpoint.arrays[key] else { continue }
            group.append(value)
            groupBytes += value.nbytes
            if groupBytes >= 256 << 20 {
                eval(group)
                group.removeAll()
                groupBytes = 0
            }
        }
        eval(group)
        return checkpoint
    }

    /// The file's first block, for format sniffing. One tar header (512 bytes) is read because a
    /// `.nemo`'s ustar magic sits at offset 257, past a 4-byte peek. A missing file returns empty, so
    /// the safetensors path raises its own error for it as it always has.
    ///
    /// - Throws: `NFKMLXError.checkpointNotReadable` for a file that exists but cannot be read. Treating
    ///   it as empty would send a `.pth` to the safetensors reader, which reports only its extension.
    private static func leadingBytes(of url: URL) throws -> Data {
        guard FileManager.default.fileExists(atPath: url.path) else {
            return Data()
        }
        do {
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            return try handle.read(upToCount: 512) ?? Data()
        } catch {
            throw NFKMLXError.checkpointNotReadable(
                "\(url.path) exists but cannot be read: \(error.localizedDescription)")
        }
    }

    /// Writes every parameter of `module` to a safetensors file in the module's own layout.
    ///
    /// This is the output of fine-tuning and the input of the model's existing
    /// `backendWith…weightsURL:` factory, so a customized model needs no separate loading path. The
    /// file records its layout in metadata, which ``loadCheckpoint(url:)`` reads back.
    ///
    /// Non-trainable parameters are included, so a model carrying batch-normalization running
    /// statistics reloads complete. `extraArrays` joins them under its own keys, for a constant a model
    /// keeps off its parameters that its loader reads back, such as a stored filterbank.
    public static func save(_ module: Module, extraArrays: [String: MLXArray] = [:], to url: URL) throws {
        guard url.pathExtension == "safetensors" else {
            throw NFKMLXError.checkpointNotWritable(
                "a checkpoint must be written as .safetensors to carry its layout metadata, "
                + "and \(url.lastPathComponent) is not")
        }
        eval(module)
        let arrays = Dictionary(uniqueKeysWithValues: module.parameters().flattened())
            .merging(extraArrays) { parameter, _ in parameter }

        // A module holding quantized layers records their geometry, so the file cannot be read back
        // into an unquantized structure by mistake. Quantization here is uniform (one bits/groupSize
        // per module), which is what the single metadata entry can say.
        var metadata = [layoutKey: mlxLayout]
        // A module mixing affine layers with MXFP4 experts records the affine geometry, which is what
        // `matchStructure` rebuilds; the packed experts are recognized by their own dtypes on load.
        let quantizedLeaves = module.leafModules().flattened().compactMap { $0.1 as? Quantized }
        if let quantized = quantizedLeaves.first(where: { $0.mode == .affine }) ?? quantizedLeaves.first {
            metadata[quantizationKey] = "\(quantized.bits):\(quantized.groupSize)"
                + (quantized.mode == .affine ? "" : ":\(quantized.mode.rawValue)")
        }
        // A periodic checkpoint overwrites the only copy of the run's progress. Writing in place means
        // a process killed part way through the write destroys both the new state and the previous
        // one, which is exactly the suspension this checkpoint exists to survive.
        try NFKMLXSaveDirectory.replacing(url) { try MLX.save(arrays: arrays, metadata: metadata, url: $0) }
    }

    /// Receives the module's expected parameter names and the checkpoint's, whenever a load is verified.
    /// Working out a reference model's key remap means seeing both sides, and the thrown error can only
    /// carry a summary. Tests set this; nothing in the shipping path does.
    nonisolated(unsafe) static var diagnosticsHandler: ((_ expected: [String], _ provided: [String]) -> Void)?

    /// Applies `mapped` (checkpoint keys already remapped and transposed to MLX layout) to `module`,
    /// verifying first that the checkpoint covers every parameter the module expects.
    ///
    /// - Parameter mapped: the checkpoint's tensors under the module's parameter names.
    /// - Parameter module: the module the tensors load into.
    /// - Parameter strict: when true (the default), a parameter the checkpoint does not supply throws
    ///   ``NFKMLXError/weightsMismatch(_:)`` rather than leaving it randomly initialized. Pass false only
    ///   for a deliberate partial load.
    ///
    /// Keys the checkpoint carries that the module does not use are harmless (optimizer state, a teacher
    /// branch, `num_batches_tracked`), so they do not fail the load. A key under a part the module declares
    /// and does not have (an optional layer or parameter that is nil), or one whose nesting differs from the
    /// module's, throws ``NFKMLXError/weightsMismatch(_:)`` naming it, whatever `strict` is, and the module
    /// keeps the parameters it had.
    /// - Parameter verifyShapes: when true, a parameter the checkpoint supplies at a shape the module
    ///   does not expect throws rather than being adopted silently. This is correct ONLY where every
    ///   built shape already equals the checkpoint's — the dense decoder, whose widths come straight
    ///   from `config.json`. It is WRONG wherever a module builder uses a shape the checkpoint then
    ///   corrects through MLX's adoption: Conv-TasNet's placeholder `.base` widths, and Gemma E4B's
    ///   feed-forward-doubling heuristic, both load right only because adoption reshapes them. Those
    ///   leave it off (the default), and shape adoption being load-bearing in several builders is why
    ///   this cannot be turned on globally. Default off.
    public static func apply(_ mapped: [(String, MLXArray)], to module: Module,
                             strict: Bool = true, verifyShapes: Bool = false) throws {
        if strict {
            try verifyCoverage(of: mapped, for: module, verifyShapes: verifyShapes)
        }
        let parameters = ModuleParameters.unflattened(mapped)
        let unplaceable = unplaceableKeys(of: parameters.asItem(), in: module)
        guard unplaceable.isEmpty else {
            throw NFKMLXError.weightsMismatch(describe(unplaceable: unplaceable))
        }
        do {
            try module.update(parameters: parameters, verify: .none)
        } catch let error as UpdateError {
            throw NFKMLXError.weightsMismatch(error.localizedDescription)
        }
        NFKLinear.adopt(in: module)
        eval(module)
    }

    /// The keys `Module.update(parameters:)` ends the process on: a tensor under a part that is nil, or at a
    /// nesting the module does not have. A key the module does not declare at all is ignored there, and here.
    private static func unplaceableKeys(of value: NestedItem<String, MLXArray>, in module: Module,
                                        at path: [String] = []) -> [String] {
        guard case .dictionary(let values) = value else { return leafKeys(of: value, at: path) }
        var keys = [String]()
        for (name, item) in module.items() {
            if let nested = values[name] {
                keys += unplaceableKeys(of: nested, at: item, path: path + [name])
            }
        }
        return keys.sorted()
    }

    private static func unplaceableKeys(of value: NestedItem<String, MLXArray>, at item: ModuleItem, path: [String]) -> [String] {
        switch (item, value) {
        case (_, .none), (.value(.parameters), .value):
            return []
        case (.value(.module(let child)), .dictionary):
            return unplaceableKeys(of: value, in: child, at: path)
        case (.array(let items), .array(let values)):
            return zip(items, values).enumerated().flatMap { index, pair in
                unplaceableKeys(of: pair.1, at: pair.0, path: path + [String(index)])
            }
        case (.dictionary(let items), .dictionary(let values)):
            return items.flatMap { name, item in
                values[name].map { unplaceableKeys(of: $0, at: item, path: path + [name]) } ?? []
            }
        default:
            return leafKeys(of: value, at: path)
        }
    }

    private static func leafKeys(of value: NestedItem<String, MLXArray>, at path: [String]) -> [String] {
        switch value {
        case .none:
            return []
        case .value:
            return [path.joined(separator: ".")]
        case .array(let values):
            return values.enumerated().flatMap { leafKeys(of: $0.element, at: path + [String($0.offset)]) }
        case .dictionary(let values):
            return values.flatMap { leafKeys(of: $0.value, at: path + [$0.key]) }
        }
    }

    private static func verifyCoverage(of mapped: [(String, MLXArray)], for module: Module,
                                       verifyShapes: Bool) throws {
        let expectedParameters = module.parameters().flattened()
        let expected = expectedParameters.map(\.0)
        let provided = Set(mapped.map(\.0))
        diagnosticsHandler?(expected, mapped.map(\.0))
        let missing = expected.filter { !provided.contains($0) }
        guard missing.isEmpty else {
            throw NFKMLXError.weightsMismatch(describe(missing: missing, expected: expected.count,
                                                       provided: provided.count))
        }
        guard verifyShapes else { return }
        // A parameter the module expects at one shape, supplied at another, is adopted wholesale by
        // `update(parameters:)` — the checkpoint loads cleanly and the model computes wrong numbers.
        // Where the module's shapes come from the release's declared config, that is a config that
        // disagrees with the weights, which this turns into a load-time error.
        let expectedShapes = Dictionary(expectedParameters.map { ($0.0, $0.1.shape) },
                                        uniquingKeysWith: { first, _ in first })
        let mismatched = mapped.compactMap { name, value -> (name: String, expected: [Int], provided: [Int])? in
            guard let shape = expectedShapes[name], shape != value.shape else { return nil }
            return (name, shape, value.shape)
        }
        guard mismatched.isEmpty else {
            throw NFKMLXError.weightsMismatch(describe(mismatched: mismatched))
        }
    }

    private static func describe(mismatched: [(name: String, expected: [Int], provided: [Int])]) -> String {
        let sample = mismatched.prefix(3)
            .map { "\($0.name) expects \($0.expected) but the checkpoint has \($0.provided)" }
            .joined(separator: "; ")
        let more = mismatched.count > 3 ? " (and \(mismatched.count - 3) more)" : ""
        return """
            the checkpoint's shape does not match the model's for \(mismatched.count) parameter(s), \
            which would load cleanly and compute wrong numbers: \(sample)\(more). \
            The configuration this model was built with likely does not match this checkpoint.
            """
    }

    private static func describe(unplaceable: [String]) -> String {
        let sample = unplaceable.prefix(5).joined(separator: ", ")
        let more = unplaceable.count > 5 ? " (and \(unplaceable.count - 5) more)" : ""
        return """
            the checkpoint supplies \(unplaceable.count) tensor(s) for a part this model was built without, \
            or at a nesting the model does not have: \(sample)\(more). \
            The configuration this model was built with likely does not match this checkpoint.
            """
    }

    private static func describe(missing: [String], expected: Int, provided: Int) -> String {
        let sample = missing.prefix(5).joined(separator: ", ")
        let more = missing.count > 5 ? " (and \(missing.count - 5) more)" : ""
        return """
            the checkpoint does not cover \(missing.count) of the model's \(expected) parameters, \
            so they would stay randomly initialized and the output would be meaningless: \(sample)\(more). \
            The checkpoint supplied \(provided) keys — the names likely need a remap for this model.
            """
    }
}
