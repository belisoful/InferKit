//
//  NFKMLXAdapterMerging.swift
//  InferKitMLX
//
//  Writes a Stable Diffusion release with LoRA adapters merged into its weights. NFKMLXSDLoRA.swift reads the
//  adapters.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit
import MLX

/// Writes a model with adapters merged into its weights, so it loads and runs without them.
///
/// @discussion A merged model cannot give an adapter another strength later. To keep the strength adjustable, load
/// the adapters beside the model instead.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXAdapterMerging)
public final class NFKMLXAdapterMerging: NSObject {

    /// Writes a copy of a Stable Diffusion release with LoRA adapters added to its weights.
    ///
    /// @discussion The model is a release folder in diffusers' layout: Stable Diffusion 1.5, 2.1, inpainting, or
    /// SDXL. The adapters are in any layout ``NFKMLXSDLoRA`` reads, and reach the UNet and the text encoders. The sum
    /// forms in float32 and takes each weight's stored type.
    ///
    /// The output folder keeps the release's tensor names, so diffusers reads it too. It holds the release's other
    /// files and leaves out weights the merge does not reach: single-file checkpoints beside the components, and
    /// further variants of a merged component. The model's own folder is not changed. The output appears when it is
    /// complete, and a failed merge leaves nothing.
    ///
    /// The call reads and writes gigabytes, so make it off the main thread. It holds one component's weights in memory
    /// at a time.
    ///
    /// - Parameters:
    ///   - adapterURLs: the adapters' safetensors files, one or more.
    ///   - strengths: a multiplier for each adapter; 1 merges it as trained.
    ///   - modelURL: the release folder.
    ///   - outputURL: the folder to write. Nothing may exist there, and it may not lie inside the model's folder.
    /// - Throws: `NFKMLXError.loRANotApplicable` when an adapter does not fit the model,
    ///   `NFKMLXError.unsupportedConfiguration` for arguments the merge cannot take, and
    ///   `NFKMLXError.checkpointNotWritable` when the output cannot be written.
    @objc(mergeAdapterURLs:strengths:intoModelAtURL:outputURL:error:)
    public static func merge(adapterURLs: [URL], strengths: [NSNumber], intoModelAt modelURL: URL, outputURL: URL) throws {
        guard NFKMLXGPU.metalLibraryURL != nil else { throw NFKMLXError.metalLibraryNotFound }
        guard !adapterURLs.isEmpty, adapterURLs.count == strengths.count,
              strengths.allSatisfy({ $0.doubleValue.isFinite }) else {
            throw NFKMLXError.unsupportedConfiguration(
                "a merge takes one adapter or more and a finite strength for each: "
                + "\(adapterURLs.count) adapters, \(strengths.count) strengths")
        }
        try requireVacant(outputURL, besides: modelURL)
        let release = try NFKSDReleaseMerge(directory: modelURL)
        defer { NFKMLXGPU.clearCache() }
        try NFKMLXErrorScope.run {
            let deltas = try release.deltas(of: zip(adapterURLs, strengths).map { ($0, $1.doubleValue) })
            try release.write(deltas, to: outputURL)
        }
    }

    private static func requireVacant(_ outputURL: URL, besides modelURL: URL) throws {
        guard !FileManager.default.fileExists(atPath: outputURL.path) else {
            throw NFKMLXError.unsupportedConfiguration("something already exists at \(outputURL.path)")
        }
        try NFKMLXSaveDirectory.requireNotInside(outputURL, of: modelURL)
    }
}

/// One adapter's change to one weight.
struct NFKSDWeightDelta {
    let down: MLXArray
    let up: MLXArray
    let strength: Float

    /// `strength · up · down` in the released layout, `[out, in]` or `[out, in, kH, kW]`, in float32.
    func value(shaped shape: [Int]) -> MLXArray {
        let rank = down.dim(0)
        let product = matmul(up.asType(.float32).reshaped([-1, rank]), down.asType(.float32).reshaped([rank, -1]))
        return product.reshaped(shape) * strength
    }
}

/// A Stable Diffusion release folder whose files take adapters' deltas.
struct NFKSDReleaseMerge {
    typealias Component = NFKMLXSDLoRA.Component
    /// The deltas for each tensor of each component, in the adapters' order.
    typealias Deltas = [Component: [String: [NFKSDWeightDelta]]]

    /// The extensions a release publishes weights under.
    static let weightExtensions: Set<String> = ["safetensors", "bin", "ckpt", "pt", "pth", "msgpack", "h5", "onnx", "onnx_data"]

    let directory: URL
    private let files: [Component: URL]

    init(directory: URL) throws {
        let directory = directory.resolvingSymlinksInPath()
        self.directory = directory
        func exists(_ name: String) -> Bool {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent(name).path)
        }
        guard exists("unet") else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(directory.lastPathComponent) is not a Stable Diffusion release folder: it has no unet/")
        }
        var files = [Component.unet: try NFKMLXSDReleaseFiles.weightsURL(in: directory, folder: "unet",
                                                                        base: "diffusion_pytorch_model")]
        for (component, folder) in [(Component.textEncoder, "text_encoder"), (.textEncoder2, "text_encoder_2")]
        where exists(folder) {
            files[component] = try NFKMLXSDReleaseFiles.weightsURL(in: directory, folder: folder, base: "model")
        }
        self.files = files
    }

    // MARK: Reading

    /// Every adapter's deltas, checked against the release's tensors.
    func deltas(of adapters: [(url: URL, strength: Double)]) throws -> Deltas {
        var deltas = Deltas()
        var releases = [Component: (names: [String: String], shapes: [String: [Int]])]()
        for (url, strength) in adapters {
            let name = url.lastPathComponent
            let parsed: NFKMLXSDLoRA.ParsedAdapter
            do {
                let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: url)
                parsed = try NFKMLXSDLoRA.ParsedAdapter(arrays: arrays, metadata: metadata)
            } catch {
                throw NFKMLXError.loRANotApplicable("\(name): \(error.localizedDescription)")
            }
            guard parsed.targets.values.contains(where: { !$0.isEmpty }) else {
                throw NFKMLXError.loRANotApplicable("\(name) holds no adapter")
            }
            for (component, targets) in parsed.targets {
                guard let file = files[component] else {
                    throw NFKMLXError.loRANotApplicable("\(name) adapts \(component.title), which this model does not have")
                }
                let release = try releases[component] ?? tensors(of: component, in: file)
                releases[component] = release
                for (spelling, target) in targets {
                    guard let key = release.names[spelling], let shape = release.shapes[key] else {
                        throw NFKMLXError.loRANotApplicable(
                            "\(name): " + NFKMLXSDLoRA.missingLayerReason(spelling, component: component))
                    }
                    let scaling = parsed.scaling(of: spelling, component: component, target: target)
                    let delta = try Self.delta(target, shape: shape, strength: Float(strength * scaling), named: "\(name)'s \(key)")
                    deltas[component, default: [:]][key, default: []].append(delta)
                }
            }
        }
        return deltas
    }

    private static func delta(_ target: NFKMLXSDLoRA.Target, shape: [Int], strength: Float, named name: String) throws
        -> NFKSDWeightDelta {
        guard let down = target.down, let up = target.up else {
            throw NFKMLXError.loRANotApplicable("\(name) lacks its down or up weight")
        }
        let rank = down.dim(0)
        let inputs = shape.dropFirst()
        // A linear layer's adapter may be stored as 1×1 kernels, so trailing unit axes are left out of the comparison.
        let downInputs = Array(down.shape.dropFirst())
        let fits = downInputs == Array(inputs) || downInputs == Array(inputs) + [1, 1] || downInputs + [1, 1] == Array(inputs)
        guard fits, up.ndim >= 2, up.dim(0) == shape[0], up.dim(1) == rank, up.size == shape[0] * rank else {
            throw NFKMLXError.loRANotApplicable(
                "\(name) is \(down.shape)·\(up.shape), which does not fit a weight of \(shape): the adapter was trained "
                + "for a different Stable Diffusion geometry")
        }
        return NFKSDWeightDelta(down: down, up: up, strength: strength)
    }

    /// The component's adaptable weights: each spelling an adapter may use with its tensor, and each tensor's shape.
    private func tensors(of component: Component, in file: URL) throws -> (names: [String: String], shapes: [String: [Int]]) {
        let suffix = ".weight"
        var names = [String: String]()
        var shapes = [String: [Int]]()
        let geometry = component == .unet ? unetGeometry() : nil
        let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: file)
        guard NFKMLXWeights.needsConvTranspose(metadata: metadata) else {
            throw NFKMLXError.unsupportedConfiguration("\(file.lastPathComponent) is not in the released layout, which a merge writes")
        }
        for (key, array) in arrays {
            guard key.hasSuffix(suffix), array.ndim == 2 || array.ndim == 4,
                  component == .unet || key.hasPrefix("text_model.encoder.layers.") else { continue }
            let path = String(key.dropLast(suffix.count))
            shapes[key] = array.shape
            names[path] = key
            names[NFKMLXSDLoRA.kohyaSpelling(NFKMLXSDLoRA.underscored(path))] = key
            if let geometry, let original = NFKMLXSDLoRA.originalPath(path, configuration: geometry) {
                names[NFKMLXSDLoRA.kohyaSpelling(NFKMLXSDLoRA.underscored(original))] = key
            }
        }
        return (names, shapes)
    }

    /// The levels `unet/config.json` states, which number the original block names. Without them such a name finds no
    /// layer and is refused.
    private func unetGeometry() -> NFKMLXSDUNetConfiguration? {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("unet/config.json")),
              let stated = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let layers = stated["layers_per_block"] as? Int, let blocks = stated["down_block_types"] as? [String] else {
            return nil
        }
        var configuration = NFKMLXSDUNetConfiguration()
        configuration.layersPerBlock = layers
        configuration.attends = blocks.map { $0.hasPrefix("CrossAttn") }
        return configuration
    }

    // MARK: Writing

    /// Writes the release with `deltas` added, under a name of its own until it is complete.
    func write(_ deltas: Deltas, to outputURL: URL) throws {
        let manager = FileManager.default
        let parent = outputURL.deletingLastPathComponent()
        let scratch = parent.appendingPathComponent(".\(UUID().uuidString)", isDirectory: true)
        do {
            try manager.createDirectory(at: scratch, withIntermediateDirectories: true)
            for path in try unmergedFiles(besides: Set(deltas.keys)) {
                let copy = scratch.appendingPathComponent(path)
                try manager.createDirectory(at: copy.deletingLastPathComponent(), withIntermediateDirectories: true)
                try NFKMLXSaveDirectory.copyFile(at: directory.appendingPathComponent(path), to: copy)
            }
            for (component, changes) in deltas {
                guard let file = files[component] else { continue }
                let folder = scratch.appendingPathComponent(file.deletingLastPathComponent().lastPathComponent, isDirectory: true)
                try manager.createDirectory(at: folder, withIntermediateDirectories: true)
                try autoreleasepool {
                    try Self.write(changes, into: file, to: folder.appendingPathComponent(file.lastPathComponent))
                }
                NFKMLXGPU.clearCache()
            }
            try manager.moveItem(at: scratch, to: outputURL)
        } catch {
            try? manager.removeItem(at: scratch)
            if error is NFKMLXError { throw error }
            throw NFKMLXError.checkpointNotWritable(
                "the merged model was not written to \(outputURL.path): \(error.localizedDescription)")
        }
    }

    private static func write(_ changes: [String: [NFKSDWeightDelta]], into file: URL, to output: URL) throws {
        var (arrays, metadata) = try MLX.loadArraysAndMetadata(url: file)
        for (key, deltas) in changes {
            guard let weight = arrays[key] else { continue }
            let sum = deltas.reduce(weight.asType(.float32)) { $0 + $1.value(shaped: weight.shape) }
            let merged = sum.asType(weight.dtype)
            eval(merged)
            arrays[key] = merged
        }
        try MLX.save(arrays: arrays, metadata: metadata.isEmpty ? ["format": "pt"] : metadata, url: output)
        if let failure = NFKMLXErrorScope.failure { throw failure }
        // A full disk can end a write without an error.
        let written = try output.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0
        guard written > arrays.values.reduce(0, { $0 + $1.nbytes }) else {
            throw NFKMLXError.checkpointNotWritable("\(output.lastPathComponent) was cut short; the disk may be full")
        }
    }

    /// The paths of the files the output takes as they are, under the release's folder.
    private func unmergedFiles(besides merged: Set<Component>) throws -> [String] {
        let mergedFolders = Set(merged.compactMap { files[$0]?.deletingLastPathComponent().lastPathComponent })
        return try Self.files(in: directory).filter { path in
            let isWeights = Self.weightExtensions.contains((path as NSString).pathExtension.lowercased())
                || path.hasSuffix(".safetensors.index.json")
            let folder = path.split(separator: "/").dropLast().first.map(String.init)
            return !isWeights || folder.map { !mergedFolders.contains($0) } ?? false
        }
    }

    /// Every visible file under `folder` by its path there. A linked folder is read as the folder it names.
    private static func files(in folder: URL) throws -> [String] {
        let manager = FileManager.default
        return try manager.contentsOfDirectory(atPath: folder.path).filter { !$0.hasPrefix(".") }.flatMap { name -> [String] in
            let item = folder.appendingPathComponent(name).resolvingSymlinksInPath()
            var isDirectory: ObjCBool = false
            guard manager.fileExists(atPath: item.path, isDirectory: &isDirectory) else { return [] }
            return isDirectory.boolValue ? try files(in: item).map { name + "/" + $0 } : [name]
        }
    }
}
