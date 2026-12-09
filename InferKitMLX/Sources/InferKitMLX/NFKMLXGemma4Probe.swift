//
//  NFKMLXGemma4Probe.swift
//  InferKitMLX
//
//  A consumer's own picture or recording classifier over Gemma 4's frozen vision or audio path.
//
//  The customization is the shared linear probe, `NFKMLXEmbeddingProbe`, over the mean of a picture's or a
//  recording's soft tokens, the rows the decoder reads. The towers stay frozen: their projections are clipped
//  linears that LoRA does not adapt, and Google publishes no training code for them. Each example is encoded
//  once, and the probe trains over the cached vectors.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

extension NFKMLXGemma4MultimodalBackend {

    /// The width of a picture's or a recording's embedding, the decoder's hidden width, which a probe over
    /// this model reads. Introduced in InferKit 0.4.0.
    @objc public var embeddingDimensions: Int { model.decoder.configuration.hiddenSize }

    /// Encodes pictures into cached embeddings `[N, embeddingDimensions]`: each picture's soft tokens at the
    /// release's budget, averaged and L2-normalized.
    ///
    /// @discussion Run this once over a training set. The tower is frozen for a probe, so an embedding never
    /// changes. Encoding is multi-second over many pictures; call it off the render thread. Introduced in
    /// InferKit 0.4.0.
    public func imageEmbeddings(for images: [CGImage]) throws -> MLXArray {
        guard !images.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a probe needs at least one picture to encode")
        }
        return concatenated(try images.map { try imageEmbedding($0) }, axis: 0)
    }

    /// Encodes 16 kHz waveforms into cached embeddings `[N, embeddingDimensions]`: each recording's soft tokens,
    /// averaged and L2-normalized. Introduced in InferKit 0.4.0.
    public func audioEmbeddings(for waveforms: [[Float]]) throws -> MLXArray {
        guard !waveforms.isEmpty else {
            throw NFKMLXError.trainingDataMismatch("a probe needs at least one recording to encode")
        }
        return concatenated(try waveforms.map { try audioEmbedding($0) }, axis: 0)
    }

    /// Wraps a trained probe as an InferKit backend: a picture under `NFKInputImage` becomes ranked
    /// `NFKClassification`s under `NFKOutputClassifications`. Introduced in InferKit 0.4.0.
    public func imageProbeBackend(probe: NFKMLXEmbeddingProbe, labels: [String]? = nil) throws -> any NFKInferenceBackend {
        try requireWidth(of: probe)
        return NFKMLXEmbeddingProbeBackend(probe: probe, identifier: "gemma4-image-probe", labels: labels) { [self] value in
            try imageEmbedding(try NFKMLXImageBridge.cgImage(fromValue: value))
        }
    }

    /// Wraps a trained probe as an InferKit backend: an `NFKAudioAsset` or WAV bytes under `NFKInputAudio`
    /// become ranked `NFKClassification`s under `NFKOutputClassifications`. Introduced in InferKit 0.4.0.
    public func audioProbeBackend(probe: NFKMLXEmbeddingProbe, labels: [String]? = nil) throws -> any NFKInferenceBackend {
        try requireWidth(of: probe)
        return NFKMLXEmbeddingProbeBackend(probe: probe, identifier: "gemma4-audio-probe", labels: labels,
                                           inputKey: NFKInputAudio) { [self] value in
            guard let waveform = NFKMLXGemmaLanguage.waveform(of: value) else {
                throw NFKMLXError.unsupportedInput
            }
            return try audioEmbedding(waveform)
        }
    }

    /// Wraps a saved picture probe as an InferKit backend, reading the probe from the file `NFKMLXWeights.save`
    /// wrote. Introduced in InferKit 0.4.0.
    @objc(imageProbeBackendWithProbeURL:labels:error:)
    public func imageProbeBackend(probeURL: URL, labels: [String]?) throws -> any NFKInferenceBackend {
        try imageProbeBackend(probe: NFKMLXEmbeddingProbe(weightsURL: probeURL), labels: labels)
    }

    /// Wraps a saved recording probe as an InferKit backend, reading the probe from the file
    /// `NFKMLXWeights.save` wrote. Introduced in InferKit 0.4.0.
    @objc(audioProbeBackendWithProbeURL:labels:error:)
    public func audioProbeBackend(probeURL: URL, labels: [String]?) throws -> any NFKInferenceBackend {
        try audioProbeBackend(probe: NFKMLXEmbeddingProbe(weightsURL: probeURL), labels: labels)
    }

    func imageEmbedding(_ image: CGImage) throws -> MLXArray {
        pooled(try model.visionSoftTokens(image))
    }

    func audioEmbedding(_ waveform: [Float]) throws -> MLXArray {
        pooled(try model.audioSoftTokens(waveform))
    }

    private func pooled(_ softTokens: MLXArray) -> MLXArray {
        let mean = softTokens.asType(.float32).mean(axis: 0, keepDims: true)
        let embedding = mean / sqrt((mean * mean).sum(axis: -1, keepDims: true))
        eval(embedding)
        return embedding
    }

    private func requireWidth(of probe: NFKMLXEmbeddingProbe) throws {
        guard probe.embedDimensions == embeddingDimensions else {
            throw NFKMLXError.trainingDataMismatch(
                "the probe reads \(probe.embedDimensions)-wide embeddings and this Gemma 4 produces \(embeddingDimensions)")
        }
    }
}
