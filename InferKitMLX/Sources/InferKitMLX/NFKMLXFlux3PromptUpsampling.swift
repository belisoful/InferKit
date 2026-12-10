//
//  NFKMLXFlux3PromptUpsampling.swift
//  InferKitMLX
//
//  `flux-3-image-klein-pup`, Black Forest Labs' prompt upsampler for FLUX 3 Image Klein: a Qwen3.5 9B decoder
//  that rewrites a request into the caption the transformer was trained on, under one of four system prompts
//  the release ships in `system_prompts.json`. Decoding is greedy, at most 3584 tokens, thinking off, with a
//  presence penalty of 1.5 for text-to-image and none for an edit. The decoder loads for a request and is
//  released after it, so a staged FLUX 3 release never holds it beside the transformer.
//

import Foundation
import InferKit
import MLX

/// FLUX 3 Image Klein's prompt upsampler, `black-forest-labs/flux-3-image-klein-pup`.
///
/// @discussion Set an instance as ``NFKMLXFlux3/promptUpsampler``. The decoder loads on the first request
/// and ``releaseResources()`` releases it, which ``NFKMLXFlux3`` calls after each caption. The release reads
/// reference images through Qwen3.5's vision tower, which InferKit does not port, so a request carrying
/// references (`i2i`, `i2i_bbox`) is refused; text-to-image requests, with or without boxes, run.
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXFlux3PromptUpsampling)
public final class NFKMLXFlux3PromptUpsampling: NSObject, NFKMLXFlux3PromptUpsampler {
    /// The release's repository.
    @objc public static let repo = "black-forest-labs/flux-3-image-klein-pup"
    /// The most tokens a caption takes.
    static let maximumTokens = 3584
    /// The presence penalty of each task family: the text-to-image prompts take 1.5 and the edits none.
    static func presencePenalty(forTask task: String) -> Float {
        task.hasPrefix("t2i") ? 1.5 : 0
    }

    /// The release directory.
    @objc public let directoryURL: URL
    /// How the decoder is held while it runs.
    @objc public let residency: NFKMLXResidency
    /// The system prompt of each task: `t2i`, `i2i`, `t2i_bbox`, `i2i_bbox`.
    @objc public let systemPrompts: [String: String]

    private var backend: (any NFKInferenceBackend)?
    private let lock = NSLock()

    /// The upsampler over a release directory, read for its `system_prompts.json`; the decoder loads on the
    /// first request.
    @objc(initWithDirectoryURL:residency:error:)
    public init(directoryURL: URL, residency: NFKMLXResidency) throws {
        let url = directoryURL.appendingPathComponent("system_prompts.json")
        guard let prompts = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: String],
              ["t2i", "t2i_bbox"].allSatisfy({ prompts[$0] != nil }) else {
            throw NFKMLXError.unsupportedConfiguration("\(url.path) holds no t2i and t2i_bbox system prompts")
        }
        self.directoryURL = directoryURL
        self.residency = residency
        systemPrompts = prompts
    }

    /// ``init(directoryURL:residency:)`` under ``NFKMLXResidency/automatic``.
    @objc(initWithDirectoryURL:error:)
    public convenience init(directoryURL: URL) throws {
        try self.init(directoryURL: directoryURL, residency: .automatic)
    }

    static let requiredFiles = NFKMLXHybridLanguage.requiredFiles + ["system_prompts.json"]

    /// Downloads the release (about 18.8 GB) into the hub cache under `cacheDirectoryURL` (the default cache
    /// when nil) and builds the upsampler. A cached file is not fetched again. The call blocks on the network.
    @objc(upsamplerWithRepo:revision:cacheDirectoryURL:error:)
    public static func upsampler(repo: String, revision: String?, cacheDirectoryURL: URL?) throws
        -> NFKMLXFlux3PromptUpsampling {
        try NFKMLXFlux3PromptUpsampling(directoryURL: try NFKMLXReleaseDownload.directory(
            repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
            required: requiredFiles, optional: NFKMLXHybridLanguage.optionalFiles,
            weights: NFKMLXHybridLanguage.weightFiles))
    }

    /// The asynchronous form of ``upsampler(repo:revision:cacheDirectoryURL:)``. The handler runs on a
    /// background queue.
    @objc(upsamplerWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func upsampler(repo: String, revision: String?, cacheDirectoryURL: URL?,
                                 completionHandler: @escaping (NFKMLXFlux3PromptUpsampling?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try upsampler(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// The request the decoder answers for one caption.
    func request(task: String, text: String) throws -> NFKInferenceRequest {
        guard let system = systemPrompts[task] else {
            throw NFKMLXError.unsupportedConfiguration("the upsampler has no system prompt for \(task)")
        }
        return NFKInferenceRequest(
            inputs: [NFKInputMessages: [["role": "system", "content": system], ["role": "user", "content": text]]],
            parameters: [NFKParameterTemperature: 0, NFKParameterMaxTokens: Self.maximumTokens,
                         NFKParameterReasoningEffort: NFKReasoningEffortLight,
                         NFKMLXGenerationParameterKey.presencePenalty: Self.presencePenalty(forTask: task),
                         NFKMLXGenerationParameterKey.reusesPromptCache: false])
    }

    @objc(upsampledPromptForTask:text:references:error:)
    public func upsampledPrompt(task: String, text: String, references: [Any]) throws -> String {
        guard references.isEmpty, !task.hasPrefix("i2i") else {
            throw NFKMLXError.unsupportedConfiguration(
                "the FLUX 3 prompt upsampler reads reference images through Qwen3.5's vision tower, which InferKit "
                + "does not port; caption an edit without the upsampler")
        }
        let request = try request(task: task, text: text)
        lock.lock(); defer { lock.unlock() }
        if backend == nil {
            backend = try NFKMLXHybridLanguage.backend(directoryURL: directoryURL, precision: .checkpoint,
                                                       residency: residency)
        }
        let result = try backend!.runInference(for: request)
        guard let caption = result.output(forKey: NFKOutputText) as? String else { throw NFKMLXError.noOutput }
        return caption.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    @objc public func releaseResources() {
        lock.lock(); defer { lock.unlock() }
        guard backend != nil else { return }
        backend = nil
        NFKMLXGPU.clearCache()
    }
}
