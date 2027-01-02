//
//  NFKTransformerAdapters.swift
//  InferKitMLX
//
//  What the diffusion transformers' LoRA recipes share: peft's Gaussian initialization, and the file diffusers' trainers save.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX
import MLXNN
import MLXRandom

enum NFKTransformerAdapters {

    /// peft's `init_lora_weights="gaussian"`: every adapter's down projection drawn from a normal of deviation 1/rank, its up
    /// projection zero.
    static func initializeGaussian(_ net: Module, rank: Int, key: MLXArray) {
        var next = key
        var parameters = [(String, MLXArray)]()
        for (path, layer) in net.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRAAdapter else { continue }
            let keys = MLXRandom.split(key: next, into: 2)
            next = keys[0]
            parameters.append(("\(path).lora_a", MLXRandom.normal(adapter.loraA.shape, key: keys[1]) * (1 / Float(rank))))
            parameters.append(("\(path).lora_b", MLXArray.zeros(adapter.loraB.shape)))
        }
        net.update(parameters: ModuleParameters.unflattened(parameters))
    }

    /// Writes `net`'s adapters to `url` as diffusers does: `transformer.<path>.lora_A.weight` and `lora_B.weight`, the rank and
    /// alpha under `lora_adapter_metadata`.
    static func save(_ net: Module, to url: URL) throws {
        var arrays = [String: MLXArray]()
        var rank = 0, alpha: Float = 0
        for (path, layer) in net.leafModules().flattened() {
            guard let adapter = layer as? NFKMLXLoRAAdapter else { continue }
            // Module `[in, rank]` and `[rank, out]` are peft's `lora_A [rank, in]` and `lora_B [out, rank]`.
            let down = adapter.loraA.transposed(1, 0), up = adapter.loraB.transposed(1, 0)
            rank = down.dim(0)
            alpha = adapter.scale * Float(rank)
            arrays["transformer.\(path).lora_A.weight"] = down
            arrays["transformer.\(path).lora_B.weight"] = up
        }
        guard !arrays.isEmpty else {
            throw NFKMLXError.loRANotApplicable("the transformer holds no adapter to save")
        }
        // diffusers writes the component's LoraConfig with each key under the component's prefix.
        let configuration: [String: Any] = ["transformer.r": rank, "transformer.lora_alpha": alpha,
                                            "transformer.init_lora_weights": "gaussian"]
        let metadata = String(decoding: try JSONSerialization.data(withJSONObject: configuration, options: [.sortedKeys]),
                              as: UTF8.self)
        try MLX.save(arrays: arrays, metadata: ["lora_adapter_metadata": metadata, "format": "pt"], url: url)
    }
}
