//
//  NFKMLXChatterboxParameterKey.swift
//  InferKitMLX
//
//  The Chatterbox options a request sets, where Objective-C reaches them.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation
import InferKit

/// The request-parameter keys for the Chatterbox options that have no core key, so an Objective-C caller
/// sets them per request the way it sets `NFKParameterTemperature`.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXChatterboxParameterKey)
public final class NFKMLXChatterboxParameterKey: NSObject {
    /// How strongly the voice's emotion is exaggerated, as an `NSNumber` float: the reference's
    /// `exaggeration`, whose default is 0.5. It overrides the backend's build-time value for one request.
    /// Introduced in InferKit 0.4.0.
    @objc public static let exaggeration = "NFKMLXParameterChatterboxExaggeration"

    /// The language of the text, as an `NSString`: one of ``NFKMLXChatterbox/supportedLanguages``, the
    /// reference's `language_id`. A backend built from the multilingual release reads it, English when
    /// absent. The English release speaks English and refuses another language.
    ///
    /// @discussion Chinese is spelled in Cangjie codes where the release directory holds
    /// `Cangjie5_TC.json`, and Korean in Jamo. Japanese kanji, Chinese word boundaries, Hebrew diacritics,
    /// and Russian stress marks reach the model as written, which is the reference's path without its
    /// optional text packages. Introduced in InferKit 0.4.0.
    @objc public static let language = "NFKMLXParameterChatterboxLanguage"
}

extension NFKMLXChatterbox {

    /// The request parameters the Chatterbox backend reads beside `NFKParameterSampleRate`.
    static let requestParameterKeys: Set<String> = [
        NFKMLXChatterboxParameterKey.exaggeration, NFKParameterTemperature, NFKParameterGuidanceScale,
        NFKParameterSeed,
    ]

    /// The request parameters a build reads: ``requestParameterKeys``, and the language on a multilingual
    /// build.
    static func requestParameterKeys(multilingual: Bool) -> Set<String> {
        multilingual ? requestParameterKeys.union([NFKMLXChatterboxParameterKey.language]) : requestParameterKeys
    }

    /// The language tag a request's text takes: the request's ``NFKMLXChatterboxParameterKey/language``,
    /// English when absent, on a multilingual build, and none on the English release, whose text path
    /// carries no tag. Throws for a value outside ``supportedLanguages`` and for another language than
    /// English on the English release.
    static func language(for request: NFKInferenceRequest, multilingual: Bool) throws -> String? {
        try language(named: request.parameter(forKey: NFKMLXChatterboxParameterKey.language), multilingual: multilingual)
    }

    /// ``language(for:multilingual:)`` for the value a request or a training example names.
    static func language(named value: Any?, multilingual: Bool) throws -> String? {
        let key = NFKMLXChatterboxParameterKey.language
        guard let value else {
            return multilingual ? "en" : nil
        }
        guard let code = (value as? String)?.lowercased(), supportedLanguages.contains(code) else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(key) is one of Chatterbox's languages: \(supportedLanguages.joined(separator: ", "))")
        }
        guard multilingual || code == "en" else {
            throw NFKMLXError.unsupportedConfiguration(
                "the English Chatterbox release speaks English; \(code) needs the multilingual release's files")
        }
        return multilingual ? code : nil
    }

    /// `base` with the request's exaggeration, where the request sets one.
    static func conditionals(_ base: NFKMLXChatterboxConditionals,
                             for request: NFKInferenceRequest) -> NFKMLXChatterboxConditionals {
        guard let value = NFKMLXGenerationBackend.number(request, NFKMLXChatterboxParameterKey.exaggeration) else {
            return base
        }
        var conditionals = base
        conditionals.t3.exaggeration = value.floatValue
        return conditionals
    }

    /// The file bytes of the clip a request carries under `NFKInputVoiceReference`: an `NFKAudioAsset`'s
    /// file, a WAV file of the samples it holds in memory, or the data itself. Nil when the request
    /// carries none.
    static func referenceClip(of request: NFKInferenceRequest) throws -> Data? {
        guard let value = request.input(forKey: NFKInputVoiceReference) else {
            return nil
        }
        if let data = value as? Data {
            return data
        }
        guard let asset = value as? NFKAudioAsset, asset.fileURL != nil || asset.pcmData != nil else {
            throw NFKMLXError.unsupportedConfiguration(
                "\(NFKInputVoiceReference) is an NFKAudioAsset with a file or samples, or WAV data")
        }
        return try asset.fileData()
    }

    /// T3's sampling settings: the reference defaults, with the request's temperature, guidance weight,
    /// and seed where it sets them.
    static func samplingOptions(for request: NFKInferenceRequest) -> NFKMLXT3SamplingOptions {
        var options = NFKMLXT3SamplingOptions()
        if let temperature = NFKMLXGenerationBackend.number(request, NFKParameterTemperature) {
            options.temperature = temperature.floatValue
        }
        if let guidance = NFKMLXGenerationBackend.number(request, NFKParameterGuidanceScale) {
            options.guidance = guidance.floatValue
        }
        if let seed = NFKMLXGenerationBackend.number(request, NFKParameterSeed) {
            options.seed = seed.uint64Value
        }
        return options
    }
}
