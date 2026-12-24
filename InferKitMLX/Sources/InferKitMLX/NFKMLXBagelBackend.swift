//
//  NFKMLXBagelBackend.swift
//  InferKitMLX
//
//  BAGEL behind the InferKit contract: answering about an image, generating an image, and editing one.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit

/// The BAGEL request parameters that have no core `NFKParameter*` key.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXBagelParameterKey)
public final class NFKMLXBagelParameterKey: NSObject {
    /// The task, as an `NSString`: ``taskAnswer``, ``taskGenerate``, or ``taskEdit``. A request without the
    /// key answers when it carries `NFKInputImage` and generates when it does not. Introduced in InferKit 0.4.0.
    @objc public static let task = "NFKMLXBagelParameterTask"
    /// Answers `NFKInputPrompt` about `NFKInputImage`, or about no image, under `NFKOutputText`. Introduced
    /// in InferKit 0.4.0.
    @objc public static let taskAnswer = "answer"
    /// Generates an image from `NFKInputPrompt` under `NFKOutputImage`. Introduced in InferKit 0.4.0.
    @objc public static let taskGenerate = "generate"
    /// Edits `NFKInputImage` as `NFKInputPrompt` describes, under `NFKOutputImage`. Introduced in InferKit 0.4.0.
    @objc public static let taskEdit = "edit"
    /// The image guidance scale, as an `NSNumber` (1.5 when generating, 2 when editing). Applies while the
    /// text guidance scale exceeds 1. Introduced in InferKit 0.4.0.
    @objc public static let imageGuidanceScale = "NFKMLXBagelParameterImageGuidanceScale"
    /// The timestep shift, as an `NSNumber` (3). Introduced in InferKit 0.4.0.
    @objc public static let timestepShift = "NFKMLXBagelParameterTimestepShift"
    /// The guidance renormalization, as an `NSNumber` holding an ``NFKMLXBagelGuidanceRenormalization``
    /// (global when generating, text-channel when editing). Introduced in InferKit 0.4.0.
    @objc public static let guidanceRenormalization = "NFKMLXBagelParameterGuidanceRenormalization"
}

extension NFKMLXBagel {

    /// The registry name. Introduced in InferKit 0.4.0.
    @objc public static let modelName = "bagel-7b-mot"

    /// The Hugging Face repository the download factories fetch. Introduced in InferKit 0.4.0.
    @objc public static let releaseRepo = "ByteDance-Seed/BAGEL-7B-MoT"

    /// The files a download fetches.
    static let releaseComponents = [
        NFKMLXReleaseComponent(required: ["config.json", "llm_config.json", "vit_config.json",
                                          "tokenizer.json", "tokenizer_config.json"],
                               optional: ["vocab.json", "merges.txt", "generation_config.json"]),
        NFKMLXReleaseComponent(required: ["ema.safetensors"]),
        NFKMLXReleaseComponent(required: ["ae.safetensors"]),
    ]

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputPrompt, NFKInputImage]

    /// The request parameters the backend reads.
    static let backendParameterKeys: Set<String> = [
        NFKMLXBagelParameterKey.task, NFKParameterMaxTokens, NFKParameterTemperature,
        NFKParameterRepetitionPenalty, NFKParameterStopSequences,
        NFKParameterWidth, NFKParameterHeight, NFKParameterSeed, NFKParameterSteps, NFKParameterGuidanceScale,
        NFKMLXBagelParameterKey.imageGuidanceScale, NFKMLXBagelParameterKey.timestepShift,
        NFKMLXBagelParameterKey.guidanceRenormalization,
    ]

    /// The model behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required) and `NFKInputImage`, and runs the task
    /// ``NFKMLXBagelParameterKey/task`` names:
    /// - answer → the reply under `NFKOutputText`. `NFKParameterMaxTokens` (500) and `NFKParameterTemperature`
    ///   (0, greedy) apply, with `NFKParameterRepetitionPenalty` on the question's tokens and the answer's and
    ///   `NFKParameterStopSequences` ending the reply before the first match. Partial replies arrive through the
    ///   job's progress.
    /// - generate → an RGB `CGImage` under `NFKOutputImage`, `NFKParameterWidth` × `NFKParameterHeight`
    ///   (1024, multiples of 16).
    /// - edit → the edited `NFKInputImage` under `NFKOutputImage`, at the image's size fitted to 512–1024
    ///   on a side and rounded to a multiple of 16.
    ///
    /// Image parameters: `NFKParameterSeed` (0), `NFKParameterSteps` (50 timesteps),
    /// `NFKParameterGuidanceScale` (the text guidance scale, 4), ``NFKMLXBagelParameterKey/imageGuidanceScale``,
    /// ``NFKMLXBagelParameterKey/timestepShift``, and ``NFKMLXBagelParameterKey/guidanceRenormalization``.
    /// A backend loaded without the generation weights refuses the image tasks. Introduced in InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        let outputs: Set<String> = autoencoder == nil ? [NFKOutputText] : [NFKOutputText, NFKOutputImage]
        return NFKMLXGenerationBackend(identifier: Self.modelName, inputKeys: Self.backendInputKeys,
                                       parameterKeys: Self.backendParameterKeys,
                                       outputKeys: outputs) { [self] request, job in
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            let image = try NFKMLXGenerationBackend.image(request, NFKInputImage)
            switch try Self.task(request, hasImage: image != nil) {
            case NFKMLXBagelParameterKey.taskAnswer:
                return try runAnswer(request, prompt: prompt, image: image, job: job)
            case NFKMLXBagelParameterKey.taskEdit:
                guard let image else { throw NFKMLXError.unsupportedInput }
                return try runImage(request, prompt: prompt, editing: image, job: job)
            default:
                return try runImage(request, prompt: prompt, editing: nil, job: job)
            }
        }
    }

    /// The task a request names, or the one its inputs imply.
    static func task(_ request: NFKInferenceRequest, hasImage: Bool) throws -> String {
        guard let named = NFKMLXGenerationBackend.parameterText(request, NFKMLXBagelParameterKey.task) else {
            return hasImage ? NFKMLXBagelParameterKey.taskAnswer : NFKMLXBagelParameterKey.taskGenerate
        }
        let known = [NFKMLXBagelParameterKey.taskAnswer, NFKMLXBagelParameterKey.taskGenerate,
                     NFKMLXBagelParameterKey.taskEdit]
        guard known.contains(named) else {
            throw NFKMLXError.unsupportedConfiguration("BAGEL has no task \"\(named)\"; it reads \(known.joined(separator: ", "))")
        }
        return named
    }

    /// The image options a request sets over the task's defaults.
    static func imageOptions(_ request: NFKInferenceRequest, editing: Bool) throws -> NFKMLXBagelImageOptions {
        func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
        var options = editing ? NFKMLXBagelImageOptions.editing : NFKMLXBagelImageOptions()
        options.timestepCount = parameter(NFKParameterSteps)?.intValue ?? options.timestepCount
        options.textGuidanceScale = parameter(NFKParameterGuidanceScale)?.floatValue ?? options.textGuidanceScale
        options.imageGuidanceScale = parameter(NFKMLXBagelParameterKey.imageGuidanceScale)?.floatValue
            ?? options.imageGuidanceScale
        options.timestepShift = parameter(NFKMLXBagelParameterKey.timestepShift)?.floatValue ?? options.timestepShift
        if let raw = parameter(NFKMLXBagelParameterKey.guidanceRenormalization) {
            guard let renormalization = NFKMLXBagelGuidanceRenormalization(rawValue: raw.intValue) else {
                throw NFKMLXError.unsupportedConfiguration("BAGEL has no guidance renormalization \(raw)")
            }
            options.renormalization = renormalization
        }
        guard options.timestepCount >= 2 else {
            throw NFKMLXError.unsupportedConfiguration("BAGEL needs at least 2 timesteps")
        }
        return options
    }

    func runAnswer(_ request: NFKInferenceRequest, prompt: String, image: CGImage?,
                   job: NFKInferenceJob) throws -> NFKInferenceResult? {
        let maximum = max(NFKMLXGenerationBackend.number(request, NFKParameterMaxTokens)?.intValue ?? 500, 1)
        let temperature = NFKMLXGenerationBackend.number(request, NFKParameterTemperature)?.floatValue ?? 0
        let penalty = try NFKMLXRepetitionPenalty.value(from: request) ?? 1
        let stops = try NFKMLXStopSequences(request: request)
        var count = 0
        let reply = try answer(question: prompt, image: image, maxTokens: maximum, temperature: temperature,
                               repetitionPenalty: penalty) { text in
            count += 1
            job.reportProgress(min(Double(count) / Double(maximum), 0.99),
                               partialResult: NFKInferenceResult(outputs: [NFKOutputText: stops?.settled(text) ?? text]))
            return job.status != .cancelled && stops?.reached(in: text) != true
        }
        if job.status == .cancelled { return nil }
        job.reportProgress(1)
        return NFKInferenceResult(outputs: [NFKOutputText: NFKMLXStopSequences.cut(reply, at: stops).text])
    }

    func runImage(_ request: NFKInferenceRequest, prompt: String, editing source: CGImage?,
                  job: NFKInferenceJob) throws -> NFKInferenceResult? {
        func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
        let options = try Self.imageOptions(request, editing: source != nil)
        job.reportProgress(0)
        let pixels = try image(prompt: prompt, editing: source,
                               width: parameter(NFKParameterWidth)?.intValue ?? 1024,
                               height: parameter(NFKParameterHeight)?.intValue ?? 1024,
                               seed: NFKMLXGenerationBackend.seed(request), options: options) { step, total in
            job.reportProgress(Double(step) / Double(total) * 0.95)
            return job.status != .cancelled
        }
        if job.status == .cancelled { return nil }
        let result = NFKMLXGenerationBackend.imageResult(try NFKMLXGenerationBackend.cgImage(pixels))
        job.reportProgress(1)
        return result
    }

    // MARK: Factories

    /// Loads a release directory and returns the model behind the InferKit contract
    /// (``inferenceBackend()``). Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try load(directoryURL: directoryURL).inferenceBackend()
    }

    /// ``backend(directoryURL:)`` with the generation half left out where `includesGeneration` is false:
    /// the decoder's generation weights and the autoencoder stay on disk, the load is about half the size,
    /// and the backend answers only. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:includesGeneration:error:)
    public static func backend(directoryURL: URL, includesGeneration: Bool) throws -> any NFKInferenceBackend {
        try load(directoryURL: directoryURL, includesGeneration: includesGeneration).inferenceBackend()
    }

    /// ``backend(directoryURL:includesGeneration:)`` with the decoder held as `residency` says: `.streamed`
    /// reads the layers that do not fit from the release on every pass, and `.automatic` streams only
    /// where the load does not fit whole. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:includesGeneration:residency:error:)
    public static func backend(directoryURL: URL, includesGeneration: Bool,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try load(directoryURL: directoryURL, includesGeneration: includesGeneration, residency: residency)
            .inferenceBackend()
    }

    /// The model from a release directory, held as `residency` says, for a caller that reads its streamed
    /// layers (``streamedLayerCount``) or builds its backend later. Introduced in InferKit 0.4.0.
    @objc(bagelWithDirectoryURL:includesGeneration:residency:error:)
    public static func bagel(directoryURL: URL, includesGeneration: Bool,
                             residency: NFKMLXResidency) throws -> NFKMLXBagel {
        try load(directoryURL: directoryURL, includesGeneration: includesGeneration, residency: residency)
    }

    /// Downloads the release (``releaseRepo`` when `repo` is nil) and returns the model behind the InferKit
    /// contract, held as `residency` says.
    ///
    /// @discussion The download is about 29.6 GB, the understanding-only load included. A file already in
    /// the cache is not fetched again. The call blocks on the network, so run it off the main and render
    /// threads. The weights are under the Apache 2.0 license. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:includesGeneration:residency:error:)
    public static func backend(repo: String?, revision: String?, cacheDirectoryURL: URL?,
                               includesGeneration: Bool, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            let directory = try NFKMLXReleaseDownload.directory(repo: repo ?? releaseRepo, revision: revision,
                                                                cacheDirectoryURL: cacheDirectoryURL,
                                                                components: releaseComponents)
            return try backend(directoryURL: directory, includesGeneration: includesGeneration, residency: residency)
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:includesGeneration:residency:)``.
    /// The handler runs on a background queue. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:includesGeneration:residency:completionHandler:)
    public static func backend(repo: String?, revision: String?, cacheDirectoryURL: URL?, includesGeneration: Bool,
                               residency: NFKMLXResidency,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                        includesGeneration: includesGeneration, residency: residency)
        }
    }

    /// Registers the backend under ``modelName``. The registry's URL is the release directory; nil is
    /// refused. Introduced in InferKit 0.4.0.
    @objc public static func register() {
        NFKMLXGenerationBackend.registerDirectoryModel(modelName) { try backend(directoryURL: $0) }
    }
}
