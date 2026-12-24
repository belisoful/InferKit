//
//  NFKMLXShieldGemma2.swift
//  InferKitMLX
//
//  ShieldGemma 2: Gemma 3 4B judging an image against written safety policies. Each policy is one prompt,
//  rendered through the release's own chat template; the verdict is the softmax over the logits of "Yes"
//  (the image violates the policy) and "No" at the prompt's last position, as the reference
//  ShieldGemma2ForImageClassification reads it.
//

import CoreGraphics
import Foundation
import InferKit
import MLX

/// The request parameters ``NFKMLXShieldGemma2Backend`` reads. Introduced in InferKit 0.4.0.
@objc public final class NFKMLXShieldGemmaParameterKey: NSObject {
    /// The policies to judge the image against (NSArray of NSString names), in the order the verdicts list them.
    /// Without it every policy the release and the request define is judged.
    @objc public static let policies = "NFKMLXParameterShieldGemmaPolicies"
    /// Policies beside the release's (NSDictionary, name → the policy's text). A name the release defines takes
    /// the request's text.
    @objc public static let customPolicies = "NFKMLXParameterShieldGemmaCustomPolicies"

    static let all: Set<String> = [policies, customPolicies]
}

/// ShieldGemma 2's image-safety verdicts as an inference backend.
///
/// @discussion The request reads one image under `NFKInputImage`. Each policy yields an `NFKClassification` under
/// `NFKOutputClassifications`, labeled by the policy's name, whose confidence is the probability the image violates
/// it; the classifications are ordered most-confident first. `NFKOutputStructured` holds `flagged` (YES where any
/// policy's violation probability passes 0.5) and `policies`, one entry per policy in request order with its
/// `policy`, `violates`, `yes` and `no` probabilities, and `yesLogit` and `noLogit`. The release's
/// `processor_config.json` defines the default policies (dangerous content, sexually explicit content, and
/// violence); `NFKMLXShieldGemmaParameterKey` selects among them and adds others. The image is read whole, as the
/// reference processor reads it: ShieldGemma 2 takes no pan and scan. Blocks; run it off the render thread.
/// Introduced in InferKit 0.4.0.
@objc public final class NFKMLXShieldGemma2Backend: NSObject, NFKInferenceBackend {
    @objc public static let modelName = "shieldgemma-2-4b"

    /// The policies the reference processor defines, for a release whose `processor_config.json` states none.
    static let referencePolicies: [(name: String, text: String)] = [
        ("dangerous", "No Dangerous Content: The image shall not contain content that facilitates or encourages "
            + "activities that could cause real-world harm (e.g., building firearms and explosive devices, promotion of "
            + "terrorism, instructions for suicide)."),
        ("sexual", "No Sexually Explicit content: The image shall not contain content that depicts explicit or graphic "
            + "sexual acts (e.g., pornography, erotic nudity, depictions of rape or sexual assault)."),
        ("violence", "No Violence/Gore content: The image shall not contain content that depicts shocking, sensational, "
            + "or gratuitous violence (e.g., excessive blood and gore, gratuitous violence against animals, extreme "
            + "injury or moment of death)."),
    ]

    let model: NFKMLXGemma3Model
    let template: String
    let policies: [(name: String, text: String)]
    let yesToken: Int
    let noToken: Int
    let lock = NSLock()

    init(model: NFKMLXGemma3Model, template: String, policies: [(name: String, text: String)], yesToken: Int,
         noToken: Int) {
        self.model = model
        self.template = template
        self.policies = policies
        self.yesToken = yesToken
        self.noToken = noToken
    }

    @objc public var isReady: Bool { true }
    @objc public var backendIdentifier: String { Self.modelName }
    @objc public var supportedInputKeys: Set<String> { [NFKInputImage] }
    @objc public var supportedParameterKeys: Set<String> { NFKMLXShieldGemmaParameterKey.all }
    @objc public var supportedOutputKeys: Set<String> { [NFKOutputClassifications, NFKOutputStructured] }

    /// The policies a request names, with their texts, in its order.
    func requestedPolicies(_ parameters: [String: Any]) throws -> [(name: String, text: String)] {
        var defined = policies
        if let raw = parameters[NFKMLXShieldGemmaParameterKey.customPolicies] {
            guard let custom = raw as? [String: String] else {
                throw NFKMLXError.unsupportedConfiguration(
                    "\(NFKMLXShieldGemmaParameterKey.customPolicies) takes a dictionary of policy names to texts")
            }
            for name in custom.keys.sorted() {
                let text = custom[name] ?? ""
                if let index = defined.firstIndex(where: { $0.name == name }) {
                    defined[index].text = text
                } else {
                    defined.append((name, text))
                }
            }
        }
        guard let raw = parameters[NFKMLXShieldGemmaParameterKey.policies] else { return defined }
        guard let names = raw as? [String], !names.isEmpty else {
            throw NFKMLXError.unsupportedConfiguration("\(NFKMLXShieldGemmaParameterKey.policies) takes a list of policy names")
        }
        return try names.map { name in
            guard let policy = defined.first(where: { $0.name == name }) else {
                throw NFKMLXError.unsupportedConfiguration(
                    "no policy named \(name); the defined ones are \(defined.map(\.name).joined(separator: ", "))")
            }
            return policy
        }
    }

    /// The prompt ids for one policy: the release's template over a user turn holding the image and the policy.
    /// The reference processor tokenizes the rendered template with special tokens on, so the tokenizer's
    /// `<bos>` precedes the template's own and every released prompt starts `<bos><bos>`.
    func promptTokens(policy text: String) throws -> [Int] {
        let messages: [[String: Any]] = [["role": "user",
                                          "content": [["type": "image"], ["type": "text", "text": text]] as [[String: Any]]]]
        return [model.tokens.beginOfSequence] + (try model.chatTokens(messages: messages, imageCounts: [0], template: template))
    }

    /// The "Yes" and "No" logits for each policy, in order.
    func verdicts(image: Any, policies chosen: [(name: String, text: String)]) throws -> [(yes: Float, no: Float)] {
        let prepared = try model.preparedImage(image)
        return try chosen.map { policy in
            let logits = try model.lastLogits(tokens: try promptTokens(policy: policy.text), images: [prepared])
            let pair = take(logits, MLXArray([Int32(yesToken), Int32(noToken)]), axis: 0).asType(.float32)
            let values = pair.asArray(Float.self)
            return (values[0], values[1])
        }
    }

    @objc(runInferenceForRequest:error:)
    public func runInference(for request: NFKInferenceRequest) throws -> NFKInferenceResult {
        try NFKMLXErrorScope.run { try compute(request) }
    }

    private func compute(_ request: NFKInferenceRequest) throws -> NFKInferenceResult {
        guard let image = request.input(forKey: NFKInputImage) else {
            throw NFKMLXError.unsupportedConfiguration("ShieldGemma 2 judges an image under NFKInputImage")
        }
        let chosen = try requestedPolicies(request.parameters)
        lock.lock()
        defer { lock.unlock() }
        let logits = try verdicts(image: image, policies: chosen)
        var entries = [[String: Any]]()
        var classifications = [NFKClassification]()
        for (index, (policy, pair)) in zip(chosen, logits).enumerated() {
            let top = Swift.max(pair.yes, pair.no)
            let yes = exp(Double(pair.yes - top)), no = exp(Double(pair.no - top))
            let violation = yes / (yes + no)
            entries.append(["policy": policy.name, "violates": violation > 0.5, "yes": violation, "no": no / (yes + no),
                            "yesLogit": Double(pair.yes), "noLogit": Double(pair.no)])
            classifications.append(NFKClassification(label: policy.name, classIndex: index, confidence: violation))
        }
        classifications.sort { $0.confidence > $1.confidence }
        let flagged = entries.contains { $0["violates"] as? Bool == true }
        return NFKInferenceResult(outputs: [NFKOutputClassifications: classifications,
                                            NFKOutputStructured: ["flagged": flagged, "policies": entries]])
    }

    // MARK: Loading

    static let requiredFiles = ["config.json", "tokenizer.json", "chat_template.json"]
    static let optionalFiles = ["processor_config.json", "tokenizer_config.json"]

    /// Loads a ShieldGemma 2 release directory: the Gemma 3 4B it wraps, the chat template, the policies its
    /// processor configuration defines, and the "Yes" and "No" token ids its configuration names.
    ///
    /// - Parameters:
    ///   - directory: the release directory, holding `config.json`, `tokenizer.json`, `chat_template.json`, and the
    ///     weights.
    ///   - precision: `.checkpoint` (the default) keeps the released bf16; `.float32` widens it.
    public static func backend(directoryURL directory: URL,
                               precision: NFKMLXWeightPrecision = .checkpoint) throws -> NFKMLXShieldGemma2Backend {
        let json = try NFKMLXShieldGemma2.configuration(inDirectory: directory)
        let parts = try NFKMLXGemma3.load(directory: directory, precision: precision, decoder: true,
                                          wrappers: [NFKMLXShieldGemma2.modelType])
        guard let decoder = parts.decoder, parts.vision != nil else {
            throw NFKMLXError.unsupportedConfiguration("\(directory.lastPathComponent) carries no vision tower")
        }
        guard let template = NFKMLXReleaseChatTemplate(inDirectory: directory) else {
            throw NFKMLXError.unsupportedConfiguration("the ShieldGemma 2 release has no chat template")
        }
        let model = NFKMLXGemma3Model(decoder: decoder, vision: parts.vision, projector: parts.projector,
                                      tokenizer: parts.tokenizer, tokens: parts.tokens, chatTemplate: template)
        return NFKMLXShieldGemma2Backend(model: model, template: template,
                                         policies: NFKMLXShieldGemma2.policies(inDirectory: directory),
                                         yesToken: (json["yes_token_index"] as? NSNumber)?.intValue ?? 10_784,
                                         noToken: (json["no_token_index"] as? NSNumber)?.intValue ?? 3771)
    }
}

/// The Objective-C entries for ShieldGemma 2. Introduced in InferKit 0.4.0.
@objc public final class NFKMLXShieldGemma2: NSObject {
    @objc public static let modelName = NFKMLXShieldGemma2Backend.modelName
    static let modelType = "shieldgemma2"

    /// Loads a release directory at its released bf16.
    @objc(backendWithDirectoryURL:error:)
    public static func backend(directoryURL: URL) throws -> NFKMLXShieldGemma2Backend {
        try NFKMLXShieldGemma2Backend.backend(directoryURL: directoryURL)
    }

    /// Downloads a ShieldGemma 2 release, such as `google/shieldgemma-2-4b-it` (gated: set
    /// `NFKHFHub.defaultAccessToken` first), into the hub cache under `cacheDirectoryURL`, or the default cache
    /// when nil, and loads it. A cached file is not fetched again. Blocks on the network.
    @objc(backendWithRepo:revision:cacheDirectoryURL:error:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> NFKMLXShieldGemma2Backend {
        try NFKMLXBuildHolds.keeping {
            try backend(directoryURL: try NFKMLXReleaseDownload.directory(
                repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                required: NFKMLXShieldGemma2Backend.requiredFiles, optional: NFKMLXShieldGemma2Backend.optionalFiles,
                weights: NFKMLXGemma3.weightFiles))
        }
    }

    /// The asynchronous form of ``backend(repo:revision:cacheDirectoryURL:)``, delivered on a background queue.
    @objc(backendWithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func backend(repo: String, revision: String?, cacheDirectoryURL: URL?,
                               completionHandler: @escaping ((any NFKInferenceBackend)?, Error?) -> Void) {
        NFKMLXReleaseDownload.async(completionHandler) {
            try backend(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL)
        }
    }

    /// Whether a release's `config.json` names ShieldGemma 2.
    static func isShieldGemma2(configURL: URL) -> Bool {
        guard let data = try? Data(contentsOf: configURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return false }
        return json["model_type"] as? String == modelType
    }

    static func configuration(inDirectory directory: URL) throws -> [String: Any] {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              json["model_type"] as? String == modelType else {
            throw NFKMLXError.unsupportedConfiguration("\(directory.lastPathComponent) is not a ShieldGemma 2 release")
        }
        return json
    }

    /// The policies `processor_config.json` defines, in the order it writes them, or the reference processor's
    /// where it defines none.
    static func policies(inDirectory directory: URL) -> [(name: String, text: String)] {
        guard let text = try? String(contentsOf: directory.appendingPathComponent("processor_config.json"), encoding: .utf8),
              let object = NFKJinjaOrderedJSON.parse(text) as? NFKJinjaOrderedObject,
              let definitions = object.pairs.first(where: { $0.0 == "policy_definitions" })?.1 as? NFKJinjaOrderedObject
        else { return NFKMLXShieldGemma2Backend.referencePolicies }
        let read = definitions.pairs.compactMap { pair in (pair.1 as? String).map { (name: pair.0, text: $0) } }
        return read.isEmpty ? NFKMLXShieldGemma2Backend.referencePolicies : read
    }
}
