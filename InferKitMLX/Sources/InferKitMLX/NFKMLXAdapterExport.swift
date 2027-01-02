//
//  NFKMLXAdapterExport.swift
//  InferKitMLX
//
//  A trained LoRA written as PEFT's `save_pretrained` writes one: `adapter_model.safetensors` beside the
//  `adapter_config.json` that states its scaling, which `NFKMLXDecoderAdapters` holds beside a release's
//  layers and PEFT loads over the published model.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN

enum NFKMLXAdapterExport {

    static let weightsName = "adapter_model.safetensors"
    static let configurationName = "adapter_config.json"

    /// Writes every adapter `model` holds into `directory`, created where missing.
    ///
    /// - Parameters:
    ///   - baseModel: the repository PEFT reads the base model from, or nil to leave the caller to name it.
    ///   - prefix: what a stored name starts with. PEFT's own save writes `base_model.model.`; a release whose
    ///     transformers model loads its adapter itself stores the bare path.
    ///   - storedName: a layer's path in `model` as the published implementation's module path.
    ///
    /// - Throws: `NFKMLXError.checkpointNotWritable` when the model holds no adapter, or holds adapters of
    ///   different ranks or scales, which one `r` and `lora_alpha` do not state.
    static func write(adaptersOf model: Module, to directory: URL, baseModel: String?,
                      prefix: String = "base_model.model.", storedName: (String) -> String) throws {
        var arrays = [String: MLXArray]()
        var targets = Set<String>()
        var settings: (rank: Int, scale: Float, dropout: Float)?
        for (path, layer) in model.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRAAdapter else { continue }
            let rank = adapter.loraA.dim(1)
            guard settings.map({ $0.rank == rank && $0.scale == adapter.scale }) ?? true else {
                throw NFKMLXError.checkpointNotWritable("the network's adapters differ in rank or scale; one adapter file states one of each")
            }
            let dropout = (layer as? NFKMLXLoRALinear)?.dropout ?? (layer as? NFKMLXQuantizedLoRALinear)?.dropout
            settings = (rank, adapter.scale, dropout ?? 0)
            let stored = storedName(path)
            targets.insert(String(stored.split(separator: ".").last ?? ""))
            arrays["\(prefix)\(stored).lora_A.weight"] = adapter.loraA.transposed().asType(.float32)
            arrays["\(prefix)\(stored).lora_B.weight"] = adapter.loraB.transposed().asType(.float32)
        }
        guard let settings else {
            throw NFKMLXError.checkpointNotWritable("the network holds no LoRA adapter to write")
        }
        let configuration: [String: Any] = [
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": baseModel ?? NSNull(),
            "r": settings.rank, "lora_alpha": Double(settings.scale * Float(settings.rank)),
            "lora_dropout": Double(settings.dropout), "target_modules": targets.sorted(), "bias": "none",
            "fan_in_fan_out": false, "use_rslora": false, "use_dora": false, "inference_mode": true,
        ]
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try NFKMLXReleaseCopy.write(arrays, to: directory.appendingPathComponent(weightsName))
        try JSONSerialization.data(withJSONObject: configuration, options: [.prettyPrinted, .sortedKeys])
            .write(to: directory.appendingPathComponent(configurationName), options: .atomic)
    }
}
