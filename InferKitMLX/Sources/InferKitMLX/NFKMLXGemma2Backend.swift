//
//  NFKMLXGemma2Backend.swift
//  InferKitMLX
//
//  Gemma 2 as a language model: a release run on the Gemma 3 decoder at Gemma 2's geometry
//  (`NFKMLXGemma2Configuration.decoder`), through that decoder's cache, conversations, streamed layers,
//  drafting, and held adapters. SANA's caption encoder is `NFKMLXGemma2Net`, which reads the same directory.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit

/// Building Gemma 2 language models from release directories: the 2B, 9B, and 27B, instruction-tuned or not.
///
/// @discussion The backend is an `NFKMLXGemma3Backend`, which reads a prompt or messages and writes text. Gemma 2's
/// template takes no system turn; a system message opens the first user turn. Introduced in InferKit 0.4.0.
@objc(NFKMLXGemma2)
public final class NFKMLXGemma2: NSObject {

    /// The identifier a Gemma 2 backend reports.
    @objc public static let modelName = "gemma2"

    /// The repository of the instruction-tuned 2B. It is gated behind the Gemma Terms of Use.
    @objc public static let repository = "google/gemma-2-2b-it"

    /// Builds a backend from a release directory, its decoder held as `residency` says, with `adapters` held
    /// beside its layers at their strengths. `NFKParameterAdapterStrengths` sets a run's strengths.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` for a directory that holds another model.
    public static func backend(directoryURL directory: URL, precision: NFKMLXWeightPrecision = .float32,
                               residency: NFKMLXResidency = .automatic,
                               adapters: [(url: URL, strength: Float)] = []) throws -> any NFKInferenceBackend {
        try requireGemma2(directory)
        return try NFKMLXGemma3.backend(
            model: try NFKMLXGemma3.model(directoryURL: directory, precision: precision, residency: residency),
            identifier: modelName, directoryURL: directory, adapters: adapters)
    }

    /// The Objective-C entry: builds a backend from a release directory at float32.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: .float32)
    }

    /// The Objective-C entry: builds a backend from a release directory at `precision`, its decoder held as
    /// `residency` says.
    @objc(backendWithDirectoryURL:precision:residency:error:)
    public static func backend(directoryURL: URL, precision: NFKMLXWeightPrecision,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try backend(directoryURL: directoryURL, precision: precision, residency: residency, adapters: [])
    }

    /// Builds a backend from a release with a smaller Gemma 2 drafting for it at 4 bits, such as the 9B with the
    /// 2B. `NFKMLXGenerationParameterKey.draftTokens` sets the proposals per round, and 0 decodes without the draft.
    @objc(backendWithDirectoryURL:draftDirectoryURL:precision:residency:error:)
    public static func backend(directoryURL directory: URL, draftDirectoryURL: URL, precision: NFKMLXWeightPrecision,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try requireGemma2(directory)
        return try NFKMLXGemma3.backend(
            model: try NFKMLXGemma3.model(directoryURL: directory, draftDirectoryURL: draftDirectoryURL,
                                          precision: precision, residency: residency),
            identifier: modelName, directoryURL: directory)
    }

    /// Downloads a Gemma 2 release, such as ``repository``, and builds the backend.
    ///
    /// @discussion Google's repositories are gated: set `NFKHFHub.defaultAccessToken` before the first download. A
    /// cached file is not fetched again. The call blocks on the network; call it off the render thread.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try backend(directoryURL: try NFKMLXGemma3.releaseDirectory(repo: repo, revision: revision,
                                                                        cacheDirectoryURL: cacheDirectoryURL))
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:)``.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Whether a release's `config.json` names a Gemma 2.
    static func isGemma2(configURL: URL) -> Bool {
        guard let data = try? Data(contentsOf: configURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return json["model_type"] as? String == NFKMLXGemma2Configuration.modelType
    }

    /// Throws for a directory whose configuration this decoder does not read as a Gemma 2.
    static func requireGemma2(_ directory: URL) throws {
        _ = try NFKMLXGemma2Configuration.configuration(fromHuggingFace: directory.appendingPathComponent("config.json"))
    }
}
