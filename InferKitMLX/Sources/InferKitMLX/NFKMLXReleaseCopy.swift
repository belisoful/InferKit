//
//  NFKMLXReleaseCopy.swift
//  InferKitMLX
//
//  A fine-tuned model written as a release directory: its weights beside the files that describe the
//  release it came from, so the model's own directory factory loads the result.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import MLX

enum NFKMLXReleaseCopy {

    /// Copies every file of `release` that is not weights (its configuration, tokenizer, template, and
    /// processor settings) into `directory`, replacing a file already there. `omitted` names files to leave out.
    static func describe(_ directory: URL, as release: URL, omitting omitted: Set<String> = []) throws {
        let manager = FileManager.default
        let weights: Set<String> = ["safetensors", "bin", "pth", "pt"]
        for name in try manager.contentsOfDirectory(atPath: release.path) {
            let source = release.appendingPathComponent(name)
            var isDirectory: ObjCBool = false
            guard manager.fileExists(atPath: source.path, isDirectory: &isDirectory), !isDirectory.boolValue,
                  !weights.contains(source.pathExtension), name != "model.safetensors.index.json", !omitted.contains(name) else { continue }
            try NFKMLXSaveDirectory.copyFile(at: source, to: directory.appendingPathComponent(name))
        }
    }

    /// Writes `arrays`, in the release's own names and layout, to `url`. The metadata is transformers' own,
    /// which reads as PyTorch's layout.
    static func write(_ arrays: [String: MLXArray], to url: URL) throws {
        eval(Array(arrays.values))
        try NFKMLXSaveDirectory.replacing(url) { try MLX.save(arrays: arrays, metadata: ["format": "pt"], url: $0) }
    }
}
