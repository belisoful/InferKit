//
//  NFKMLXFlux3Backend.swift
//  InferKitMLX
//
//  FLUX 3 Image Klein text-to-image and reference editing behind the InferKit contract.
//
//  Introduced in InferKit 0.4.0.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// The FLUX 3 Image Klein request parameters that have no core `NFKParameter*` key.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXFlux3ParameterKey)
public final class NFKMLXFlux3ParameterKey: NSObject {
    /// The boxes that place elements on the image: an array of ``NFKMLXFlux3Box``, or the box rows as
    /// dictionaries or JSON text (`{"id", "desc", "bbox"}`, or `{"id", "desc", "from", "src_bbox", "tgt_bbox"}`
    /// for an edit), coordinates `[y_min, x_min, y_max, x_max]` from 0 to 1. Introduced in InferKit 0.4.0.
    @objc public static let boxes = "NFKMLXFlux3ParameterBoxes"
    /// The schedule's shift α as an `NSNumber`. See ``NFKMLXFlux3/alpha``, which a request without the key
    /// reads. Introduced in InferKit 0.4.0.
    @objc public static let alpha = "NFKMLXFlux3ParameterAlpha"
}

extension NFKMLXFlux3 {

    /// The request inputs the backend reads.
    static let backendInputKeys: Set<String> = [NFKInputPrompt, NFKInputNegativePrompt, NFKInputImages]

    /// The request parameters the backend reads.
    static let backendParameterKeys: Set<String> = [
        NFKParameterWidth, NFKParameterHeight, NFKParameterSeed, NFKParameterSteps, NFKParameterGuidanceScale,
        NFKMLXFlux3ParameterKey.boxes, NFKMLXFlux3ParameterKey.alpha,
    ]

    /// The model behind the InferKit contract.
    ///
    /// @discussion The backend reads `NFKInputPrompt` (required) and `NFKInputNegativePrompt`, and returns an
    /// RGB `CGImage` under `NFKOutputImage`. `NFKInputImages` holds the reference images an edit is
    /// conditioned on, up to 10 (an array of `CGImage` or `MTLTexture`, or one). The model's
    /// ``promptUpsampler``, where set, rewrites the prompt first; the caption it encoded is the model's
    /// ``lastEncodedPrompt``.
    ///
    /// Parameters: `NFKParameterWidth` and `NFKParameterHeight` (1024, multiples of 16), `NFKParameterSeed`
    /// (0), `NFKParameterSteps` and `NFKParameterGuidanceScale` (the model's ``steps`` and ``guidance``; the
    /// distilled release ignores guidance and the negative prompt), ``NFKMLXFlux3ParameterKey/boxes``, and
    /// ``NFKMLXFlux3ParameterKey/alpha``. A request's steps, guidance, and α apply to that request only.
    /// Introduced in InferKit 0.4.0.
    @objc(inferenceBackend)
    public func inferenceBackend() -> any NFKInferenceBackend {
        NFKMLXGenerationBackend(identifier: isFlowMap ? Self.modelName : Self.baseModelName,
                                inputKeys: Self.backendInputKeys,
                                parameterKeys: NFKMLXDiTAdapters.parameterKeys(Self.backendParameterKeys,
                                                                               holding: adapterStrengths),
                                outputKeys: [NFKOutputImage]) { [self] request, job in
            let prompt = try NFKMLXGenerationBackend.requiredText(request, NFKInputPrompt)
            let negative = NFKMLXGenerationBackend.text(request, NFKInputNegativePrompt)
            func parameter(_ key: String) -> NSNumber? { NFKMLXGenerationBackend.number(request, key) }
            let referenceImages = try NFKMLXGenerationBackend.images(request, NFKInputImages)
            let references = try referenceImages.map { try Self.pixels($0) }
            let boxes = try Self.boxes(request.parameter(forKey: NFKMLXFlux3ParameterKey.boxes))
            let (savedSteps, savedGuidance, savedAlpha) = (steps, guidance, alpha)
            defer { (steps, guidance, alpha) = (savedSteps, savedGuidance, savedAlpha) }
            steps = parameter(NFKParameterSteps)?.intValue ?? steps
            guidance = parameter(NFKParameterGuidanceScale)?.floatValue ?? guidance
            alpha = parameter(NFKMLXFlux3ParameterKey.alpha)?.floatValue ?? alpha
            job.reportProgress(0)
            // The held adapters read the run's strengths as each step builds its graph.
            let strengths = try NFKMLXAdapterRun.strengths(for: request, loaded: adapterStrengths)
            let pixels = try NFKMLXAdapterRun.$strengths.withValue(strengths) {
                try image(forPrompt: prompt, negativePrompt: negative,
                          width: parameter(NFKParameterWidth)?.intValue ?? 1024,
                          height: parameter(NFKParameterHeight)?.intValue ?? 1024,
                          seed: NFKMLXGenerationBackend.seed(request), references: references,
                          referenceImages: referenceImages, boxes: boxes)
            }
            if job.status == .cancelled { return nil }
            let result = NFKMLXGenerationBackend.imageResult(try NFKMLXGenerationBackend.cgImage(pixels[0]))
            job.reportProgress(1)
            return result
        }
    }

    /// The boxes a request carries: ``NFKMLXFlux3Box`` values, or the reference's box rows as dictionaries or as
    /// their JSON text (`{"id", "desc", "bbox"}` for text-to-image, `{"id", "desc", "from", "src_bbox",
    /// "tgt_bbox"}` for an edit), coordinates from 0 to 1.
    static func boxes(_ value: Any?) throws -> [NFKMLXFlux3Box] {
        guard let value else { return [] }
        if let box = value as? NFKMLXFlux3Box {
            return [box]
        }
        if let text = value as? String {
            return try boxes(try JSONSerialization.jsonObject(with: Data(text.utf8)))
        }
        if let row = value as? [String: Any] {
            return [try box(row)]
        }
        guard let items = value as? [Any] else {
            throw NFKMLXError.unsupportedConfiguration(
                "NFKMLXFlux3ParameterBoxes holds NFKMLXFlux3Box values or box rows")
        }
        return try items.flatMap { try boxes($0) }
    }

    private static func box(_ row: [String: Any]) throws -> NFKMLXFlux3Box {
        func coordinates(_ key: String) throws -> [NSNumber]? {
            guard let value = row[key], !(value is NSNull) else { return nil }
            guard let numbers = value as? [NSNumber], numbers.count == 4 else {
                throw NFKMLXError.unsupportedConfiguration("a box's \(key) is [y_min, x_min, y_max, x_max]")
            }
            return numbers
        }
        let identifier = row["id"] as? String ?? "", desc = row["desc"] as? String ?? ""
        if let bbox = try coordinates("bbox") {
            return NFKMLXFlux3Box(identifier: identifier, desc: desc, bbox: bbox)
        }
        let source = try coordinates("src_bbox"), target = try coordinates("tgt_bbox")
        guard source != nil || target != nil else {
            throw NFKMLXError.unsupportedConfiguration("a box row has neither bbox nor src_bbox or tgt_bbox")
        }
        return NFKMLXFlux3Box(identifier: identifier, desc: desc, origin: row["from"] as? String ?? "",
                              source: source, target: target)
    }

    /// Assembles the model from a downloaded release directory, held as ``NFKMLXResidency/automatic``
    /// decides, and returns it behind the InferKit contract (``inferenceBackend()``). The directory's own
    /// configuration selects the distilled or the base release. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> any NFKInferenceBackend {
        try flux3(directoryURL: directoryURL).inferenceBackend()
    }

    /// ``backend(directoryURL:)`` holding the stages as `residency` says. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try flux3(directoryURL: directoryURL, residency: residency).inferenceBackend()
    }

    /// ``backend(directoryURL:residency:)`` with the transformer at `precision` and its linear layers packed to
    /// `quantizationBits` (2 to 8; 0 packs nothing), as ``flux3(directoryURL:residency:precision:quantizationBits:)``
    /// reads them. Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                               quantizationBits: Int) throws -> any NFKInferenceBackend {
        try flux3(directoryURL: directoryURL, residency: residency, precision: precision,
                  quantizationBits: quantizationBits).inferenceBackend()
    }

    /// ``backend(directoryURL:residency:)`` with LoRA adapters held beside the transformer: each a diffusers
    /// safetensors file, at the strength in `strengths` at its index. The adapters stay unmerged, so they stack,
    /// and a request sets each one's strength through `NFKParameterAdapterStrengths`, an array in the order of
    /// `adapterURLs`.
    ///
    /// - Throws: `NFKMLXError.unsupportedConfiguration` when the counts differ, and `NFKMLXError.loRANotApplicable`
    ///   when an adapter does not fit the transformer (at construction for a resident release, at the first image
    ///   for a staged one).
    ///
    /// Introduced in InferKit 0.4.0.
    @objc(backendWithDirectoryURL:residency:adapterURLs:strengths:error:)
    public static func backend(directoryURL: URL, residency: NFKMLXResidency, adapterURLs: [URL],
                               strengths: [NSNumber]) throws -> any NFKInferenceBackend {
        try flux3(directoryURL: directoryURL, residency: residency,
                  adapters: NFKMLXDiTAdapters.adapters(adapterURLs, strengths: strengths)).inferenceBackend()
    }

    /// Downloads a FLUX 3 Image Klein release and returns the model behind the InferKit contract.
    ///
    /// @discussion `repo` selects the release: `black-forest-labs/flux-3-image-klein` (distilled) or
    /// `black-forest-labs/flux-3-image-klein-base`, each about 21 GB and gated under the FLUX Kommunity
    /// License (the caller accepts it on Hugging Face and sets `NFKHFHub.defaultAccessToken` before the
    /// first download). The call blocks on the network. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?,
                               cacheDirectoryURL: URL?) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try flux3(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL).inferenceBackend()
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:)``. The handler runs on a
    /// background queue. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// ``backend(repo:revision:cacheDirectoryURL:)`` holding the stages as `residency` says. Introduced in
    /// InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               residency: NFKMLXResidency) throws -> any NFKInferenceBackend {
        try NFKMLXBuildHolds.keeping {
            try flux3(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                      residency: residency).inferenceBackend()
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:residency:)``. The handler runs
    /// on a background queue. Introduced in InferKit 0.4.0.
    @objc(backendWithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency)
        }
    }

    /// Registers the backend under ``modelName`` and ``baseModelName``. The registry's URL is the release
    /// directory; nil is refused. Introduced in InferKit 0.4.0.
    @objc public static func register() {
        NFKMLXGenerationBackend.registerDirectoryModel(modelName) { try backend(directoryURL: $0) }
        NFKMLXGenerationBackend.registerDirectoryModel(baseModelName) { try backend(directoryURL: $0) }
    }
}
