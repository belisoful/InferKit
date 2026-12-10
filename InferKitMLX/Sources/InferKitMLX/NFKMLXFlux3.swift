//
//  NFKMLXFlux3.swift
//  InferKitMLX
//

import Foundation
import CoreGraphics
import InferKit
import MLX
import MLXNN

/// A prompt upsampler for FLUX 3 Image Klein: a model that rewrites a short request into the detailed
/// caption the transformer was trained on.
///
/// @discussion Black Forest Labs ships `flux-3-image-klein-pup` for this and asks that the model never run
/// without it. ``NFKMLXFlux3`` calls the upsampler before it encodes the prompt and then calls
/// ``releaseResources()``, so a staged release never holds the upsampler beside the transformer.
/// `task` is the system prompt the request takes: `t2i`, `i2i`, `t2i_bbox`, or `i2i_bbox`. `text` is the
/// user turn, already carrying the box table for a `_bbox` task. `references` are the reference images,
/// each a `CGImage` or an `MTLTexture`. Introduced in InferKit 0.4.0.
@objc(NFKMLXFlux3PromptUpsampler)
public protocol NFKMLXFlux3PromptUpsampler: NSObjectProtocol {
    /// The caption for one request.
    @objc(upsampledPromptForTask:text:references:error:)
    func upsampledPrompt(task: String, text: String, references: [Any]) throws -> String

    /// Releases the upsampler's weights until its next request.
    @objc func releaseResources()
}

/// A bounding box that places an element of a FLUX 3 Image Klein image, in the layout the prompt upsampler
/// reads.
///
/// @discussion Coordinates are `[y_min, x_min, y_max, x_max]` from 0 to 1 with the origin at the top left. A
/// box of a text-to-image request sets ``bbox``. A box of an edit sets ``source`` (where the element is in a
/// reference), ``target`` (where it goes in the output), or both, and ``origin`` names where it comes from:
/// `ref_image_0`, `ref_image_1`, …, or `target`. Introduced in InferKit 0.4.0.
@objc(NFKMLXFlux3Box)
public final class NFKMLXFlux3Box: NSObject {
    /// The box's identifier, cited as `<identifier>` in the caption. Empty takes `obj_<n>`.
    @objc public let identifier: String
    /// What the box holds.
    @objc public let desc: String
    /// The box of a text-to-image request.
    @objc public let bbox: [NSNumber]?
    /// For an edit: the reference the element comes from, or `target`.
    @objc public let origin: String?
    /// For an edit: the element's box in its reference.
    @objc public let source: [NSNumber]?
    /// For an edit: the element's box in the output.
    @objc public let target: [NSNumber]?

    /// A text-to-image box.
    @objc(initWithIdentifier:desc:bbox:)
    public init(identifier: String, desc: String, bbox: [NSNumber]) {
        self.identifier = identifier
        self.desc = desc
        self.bbox = bbox
        self.origin = nil
        self.source = nil
        self.target = nil
    }

    /// An edit box.
    @objc(initWithIdentifier:desc:origin:source:target:)
    public init(identifier: String, desc: String, origin: String, source: [NSNumber]?, target: [NSNumber]?) {
        self.identifier = identifier
        self.desc = desc
        self.bbox = nil
        self.origin = origin
        self.source = source
        self.target = target
    }
}

/// The box table on the upsampler's 0–1000 canvas, and its reconciliation with an upsampler's answer.
enum NFKMLXFlux3Layout {
    static let scale = 1000.0

    /// A box on the canvas, each coordinate clamped to 0…1, scaled, and rounded half to even as Python's
    /// `round` does.
    static func canvas(_ box: [NSNumber]?) throws -> [Int]? {
        guard let box, !box.isEmpty else { return nil }
        guard box.count == 4 else {
            throw NFKMLXError.unsupportedConfiguration("a box is [y_min, x_min, y_max, x_max], got \(box.count) values")
        }
        return box.map { Int((max(0, min(1, $0.doubleValue)) * scale).rounded(.toNearestOrEven)) }
    }

    /// The rows the upsampler reads, in the reference's key order.
    static func rows(_ boxes: [NFKMLXFlux3Box]) throws -> [[(String, Any)]] {
        try boxes.enumerated().map { index, box in
            let identifier = box.identifier.isEmpty ? "obj_\(index + 1)" : box.identifier
            if let bbox = try canvas(box.bbox) {
                return [("id", identifier), ("bbox", bbox), ("desc", box.desc)]
            }
            let source = try canvas(box.source), target = try canvas(box.target)
            guard source != nil || target != nil else {
                throw NFKMLXError.unsupportedConfiguration("box \(index) has neither bbox nor source/target")
            }
            return [("id", identifier), ("from", box.origin ?? ""), ("src_bbox", source as Any),
                    ("tgt_bbox", target as Any), ("desc", box.desc)]
        }
    }

    /// The user turn of a `_bbox` request.
    static func upsamplingInput(prompt: String, rows: [[(String, Any)]]) -> String {
        "ORIGINAL PROMPT:\n\(prompt.trimmingCharacters(in: .whitespacesAndNewlines))\n\n"
            + "LOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at "
            + "the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, "
            + "provenance value, null, and coordinate exactly:\n\(json(rows))"
    }

    /// The task, user turn, and locked rows of a request, as the reference plans one.
    static func plan(prompt: String, boxes: [NFKMLXFlux3Box], referenceCount: Int) throws
        -> (task: String, text: String, locked: [[(String, Any)]]?) {
        let task = referenceCount > 0 ? "i2i" : "t2i"
        guard !boxes.isEmpty else { return (task, prompt, nil) }
        let locked = try rows(boxes)
        return (task + "_bbox", upsamplingInput(prompt: prompt, rows: locked), locked)
    }

    /// A list of rows as Python's `json.dumps(…, ensure_ascii=False)` writes it: `", "` and `": "`
    /// separators, keys in the rows' order.
    static func json(_ rows: [[(String, Any)]]) -> String {
        "[" + rows.map { row in
            "{" + row.map { "\(string($0.0)): \(value($0.1))" }.joined(separator: ", ") + "}"
        }.joined(separator: ", ") + "]"
    }

    private static func value(_ value: Any) -> String {
        switch value {
        case let text as String:
            return string(text)
        case let box as [Int]:
            return "[" + box.map(String.init).joined(separator: ", ") + "]"
        case let box as [NSNumber]:
            return "[" + box.map(number).joined(separator: ", ") + "]"
        case let optional as [Int]?:
            return optional.map { self.value($0) } ?? "null"
        default:
            return "null"
        }
    }

    private static func number(_ value: NSNumber) -> String {
        if CFNumberIsFloatType(value) {
            let double = value.doubleValue
            return double == double.rounded() && abs(double) < 1e16 ? String(format: "%.1f", double) : "\(double)"
        }
        return "\(value.int64Value)"
    }

    private static func string(_ text: String) -> String {
        var out = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{8}": out += "\\b"
            case "\u{c}": out += "\\f"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out + "\""
    }

    /// The caption and the box list of a text ending in a JSON list: the last `[` from which the rest parses
    /// as a list.
    static func split(_ text: String) -> (caption: String, rows: [Any]?) {
        let characters = Array(text)
        for index in stride(from: characters.count - 1, through: 0, by: -1) where characters[index] == "[" {
            let tail = String(characters[index...])
            if let data = tail.data(using: .utf8),
               let rows = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) as? [Any] {
                let caption = String(characters[..<index])
                return (caption.replacingOccurrences(of: "\\s+$", with: "", options: .regularExpression), rows)
            }
        }
        return (text.trimmingCharacters(in: .whitespacesAndNewlines), nil)
    }

    /// A box on the 0–1000 canvas, or nil where it is not one.
    static func validBox(_ value: Any?) -> [NSNumber]? {
        guard let box = value as? [Any], box.count == 4 else { return nil }
        let numbers = box.compactMap { item -> NSNumber? in
            guard let number = item as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
            return number.doubleValue.isFinite ? number : nil
        }
        guard numbers.count == 4 else { return nil }
        let (y1, x1, y2, x2) = (numbers[0].doubleValue, numbers[1].doubleValue, numbers[2].doubleValue,
                                numbers[3].doubleValue)
        guard y1 >= 0, x1 >= 0, y2 > y1, x2 > x1, y2 <= scale, x2 <= scale,
              numbers.map(\.doubleValue).max()! > 1 else { return nil }
        return numbers
    }

    static func iou(_ a: [Double], _ b: [Double]) -> Double {
        let inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return union > 0 ? inter / union : 0
    }

    static let identifierPattern = try! NSRegularExpression(pattern: "^[A-Za-z][A-Za-z0-9_]*$")

    static func isIdentifier(_ text: String) -> Bool {
        identifierPattern.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    /// A row the upsampler added, kept only where its identifier is cited as `<id>` and it is well formed.
    static func validAdded(_ row: Any, caption: String) -> [(String, Any)]? {
        guard let row = row as? [String: Any], let identifier = row["id"] as? String, isIdentifier(identifier),
              caption.contains("<\(identifier)>"), let desc = row["desc"] as? String else { return nil }
        let trimmed = desc.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if let box = validBox(row["bbox"]) {
            return [("id", identifier), ("bbox", box), ("desc", trimmed)]
        }
        let origin = row["from"] as? String
        let source = row["src_bbox"], target = row["tgt_bbox"]
        let sourceBox = source is NSNull || source == nil ? nil : validBox(source)
        let targetBox = target is NSNull || target == nil ? nil : validBox(target)
        let sourceGiven = !(source == nil || source is NSNull), targetGiven = !(target == nil || target is NSNull)
        guard let origin, origin.range(of: "^(ref_image_\\d+|target)$", options: .regularExpression) != nil,
              !(sourceGiven && sourceBox == nil), !(targetGiven && targetBox == nil),
              sourceBox != nil || targetBox != nil, (origin == "target") != (sourceBox != nil) else { return nil }
        return [("id", identifier), ("from", origin), ("src_bbox", sourceBox as Any), ("tgt_bbox", targetBox as Any),
                ("desc", trimmed)]
    }

    /// The upsampler's answer with the locked boxes re-imposed: a row re-planning a locked box under its own
    /// identifier (IoU at least 0.9) takes the locked identifier in the rows and in the caption's citations;
    /// the locked rows follow verbatim with the upsampler's description; the upsampler's own valid rows
    /// follow them.
    static func reconcile(_ answer: String, locked: [[(String, Any)]]) -> String {
        var (caption, parsed) = split(answer)
        var rows = (parsed ?? []).map { $0 as? [String: Any] }
        func field(_ row: [(String, Any)], _ key: String) -> Any? { row.first { $0.0 == key }?.1 }
        let lockedIds = Set(locked.compactMap { field($0, "id") as? String })
        let rowIds = Set(rows.compactMap { $0?["id"] as? String })
        var renamed = [String: String]()
        for lock in locked {
            guard let lockId = field(lock, "id") as? String, !rowIds.contains(lockId) else { continue }
            let lockBox = [field(lock, "bbox"), field(lock, "tgt_bbox"), field(lock, "src_bbox")]
                .compactMap { $0 as? [Int] }.first
            guard let lockBox else { continue }
            for row in rows {
                guard let row, let rowId = row["id"] as? String, renamed[rowId] == nil, !lockedIds.contains(rowId),
                      let box = validBox(row["bbox"] ?? row["tgt_bbox"] ?? row["src_bbox"]) else { continue }
                if iou(box.map(\.doubleValue), lockBox.map(Double.init)) >= 0.9 {
                    renamed[rowId] = lockId
                    break
                }
            }
        }
        for index in rows.indices {
            if let rowId = rows[index]?["id"] as? String, let lockId = renamed[rowId] {
                rows[index]?["id"] = lockId
            }
        }
        for (old, new) in renamed {
            caption = caption.replacingOccurrences(of: "<\(old)>", with: "<\(new)>")
        }
        var byId = [String: [String: Any]]()
        for row in rows {
            if let row, let rowId = row["id"] as? String, byId[rowId] == nil {
                byId[rowId] = row
            }
        }
        var out = locked.map { lock -> [(String, Any)] in
            let lockId = field(lock, "id") as? String ?? ""
            let desc = (byId[lockId]?["desc"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
            let chosen = (desc?.isEmpty == false ? desc : nil) ?? (field(lock, "desc") as? String ?? "")
            return lock.map { $0.0 == "desc" ? ("desc", chosen) : $0 }
        }
        for row in rows {
            guard let row, let added = validAdded(row, caption: caption) else { continue }
            let addedId = field(added, "id") as? String
            if !out.contains(where: { field($0, "id") as? String == addedId }) {
                out.append(added)
            }
        }
        return "\(caption) \(json(out))"
    }
}

/// Building and running FLUX 3 Image Klein from a downloaded release directory.
///
/// The release layout is the diffusers one Black Forest Labs publishes: `transformer/`, `vae/`, and
/// `text_encoder/` (a Qwen3-VL 4B with its tokenizer and chat template), with the release's own
/// `config.json` at the root stating the sampler. The step-distilled release (`flux-3-image-klein`) samples
/// 16 steps without guidance; the base release (`flux-3-image-klein-base`) samples 50 steps with
/// classifier-free guidance at 3.5. Introduced in InferKit 0.4.0.
@objc(NFKMLXFlux3)
public final class NFKMLXFlux3: NSObject {

    /// The registry name of the step-distilled release.
    @objc public static let modelName = "flux-3-image-klein"
    /// The registry name of the base release.
    @objc public static let baseModelName = "flux-3-image-klein-base"

    private let staging: NFKMLXStagedModel
    private let textEncoderStage: NFKMLXStage<NFKMLXFlux3TextEncoder>
    private let pipelineStage: NFKMLXStage<NFKMLXFlux3Pipeline>
    private let tokenizer: NFKTokenizer
    private let chatTemplate: String?

    /// Whether the release is the step-distilled flow map, which samples without guidance.
    @objc public let isFlowMap: Bool
    /// The default number of denoising steps: the release's own, 16 distilled and 50 base.
    @objc public var steps: Int
    /// The classifier-free guidance scale of the base release. A flow map ignores it, as it does a negative
    /// prompt.
    @objc public var guidance: Float
    /// The schedule's shift α. The release states 6.93; Black Forest Labs' own inference code samples at 16.
    @objc public var alpha: Float
    /// The upsampler the prompt runs through before it is encoded, or nil to send the prompt as typed. Black
    /// Forest Labs asks that the model never run without one.
    @objc public var promptUpsampler: NFKMLXFlux3PromptUpsampler?
    /// The caption the last generation encoded: the upsampler's, or the prompt as typed.
    @objc public private(set) var lastEncodedPrompt: String?

    /// Whether the text encoder and the transformer stay loaded together between images.
    @objc public var holdsStagesResident: Bool { staging.resident }

    var adapterStrengths: [Float] = []
    private let imageRopeScale: Float

    init(resident: Bool, loadTextEncoder: @escaping () throws -> NFKMLXFlux3TextEncoder,
         loadPipeline: @escaping () throws -> NFKMLXFlux3Pipeline, tokenizer: NFKTokenizer, chatTemplate: String?,
         isFlowMap: Bool, steps: Int, guidance: Float, alpha: Float, imageRopeScale: Float = 0.5) {
        self.staging = NFKMLXStagedModel(resident: resident)
        self.textEncoderStage = NFKMLXStage(loadTextEncoder)
        self.pipelineStage = NFKMLXStage(loadPipeline)
        self.tokenizer = tokenizer
        self.chatTemplate = chatTemplate
        self.isFlowMap = isFlowMap
        self.steps = steps
        self.guidance = guidance
        self.alpha = alpha
        self.imageRopeScale = imageRopeScale
        super.init()
    }

    func loadResident() throws {
        try staging.use(textEncoderStage) { _ in }
        try staging.use(pipelineStage) { _ in }
    }

    /// The sampler a release states in its root `config.json`.
    struct Sampler {
        var steps: Int
        var guidance: Float?
        var alpha: Float
        var imageRopeScale: Float
        var layers: [Int]
        var padMultiple: Int
        var maxTokens: Int
    }

    static func sampler(releaseDirectory directory: URL, flowMap: Bool) -> Sampler {
        let json = (try? Data(contentsOf: directory.appendingPathComponent("config.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
        let sampler = json["sampler"] as? [String: Any] ?? [:]
        let dit = json["dit"] as? [String: Any] ?? [:]
        let text = json["text_encoder"] as? [String: Any] ?? [:]
        return Sampler(
            steps: (sampler["steps"] as? NSNumber)?.intValue ?? (flowMap ? 16 : 50),
            guidance: (sampler["guidance"] as? NSNumber)?.floatValue ?? (flowMap ? nil : 3.5),
            alpha: (sampler["alpha"] as? NSNumber)?.floatValue ?? 6.93,
            imageRopeScale: (dit["image_rope_scale"] as? NSNumber)?.floatValue ?? 0.5,
            layers: (text["layers"] as? [NSNumber])?.map(\.intValue) ?? [4, 8, 12, 16, 20, 24, 28, 32],
            padMultiple: (text["pad_multiple"] as? NSNumber)?.intValue ?? 80,
            maxTokens: (text["max_tokens"] as? NSNumber)?.intValue ?? 8192)
    }

    /// Assembles the model from a downloaded release directory, held as ``NFKMLXResidency/automatic`` decides.
    @objc(flux3WithDirectoryURL:error:)
    public static func flux3(directoryURL: URL) throws -> NFKMLXFlux3 {
        try flux3(directoryURL: directoryURL, residency: .automatic)
    }

    /// Assembles the model from a downloaded release directory.
    ///
    /// @discussion The text encoder runs once per image and the transformer on every step. A resident
    /// release holds both; a staged one loads the encoder, encodes, releases it, and loads the transformer
    /// and autoencoder. ``NFKMLXResidency/automatic`` plans against the machine's working set: the 11.1 GB
    /// transformer and the 8.9 GB encoder stage on a 32 GB machine.
    @objc(flux3WithDirectoryURL:residency:error:)
    public static func flux3(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXFlux3 {
        try flux3(directoryURL: directoryURL, residency: residency, adapters: [])
    }

    static func flux3(directoryURL: URL, residency: NFKMLXResidency,
                      adapters: [(url: URL, strength: Float)]) throws -> NFKMLXFlux3 {
        let transformerDirectory = directoryURL.appendingPathComponent("transformer")
        let vaeDirectory = directoryURL.appendingPathComponent("vae")
        let encoderDirectory = directoryURL.appendingPathComponent("text_encoder")
        let configuration = try NFKMLXFlux3TransformerNet.configuration(
            fromHuggingFace: transformerDirectory.appendingPathComponent("config.json"))
        let sampler = sampler(releaseDirectory: directoryURL, flowMap: configuration.flowMap)
        guard let tokenizer = NFKMLXLanguage.releaseTokenizer(inDirectory: encoderDirectory) else {
            throw NFKMLXError.unsupportedConfiguration("the release's text_encoder/ tokenizer could not be read")
        }
        let template = chatTemplate(inDirectory: encoderDirectory)
        let endOfText = tokenizer.encode("<|endoftext|>").map(\.intValue)
        let padId = endOfText.count == 1 ? endOfText[0] : 151643

        let encoderBytes = try NFKMLXReleaseWeights.weightBytes(inDirectory: encoderDirectory)
        let pipelineBytes = try NFKMLXReleaseWeights.weightBytes(inDirectory: transformerDirectory)
            + NFKMLXReleaseWeights.weightBytes(inDirectory: vaeDirectory)
        let stages = [NFKMLXStageFootprint(bytes: encoderBytes), NFKMLXStageFootprint(bytes: pipelineBytes)]
        let budget = NFKMLXResidencyBudget.current()
        let placement = try NFKMLXResidencyBudget.plan(stages, residency: residency, budget: budget)
        try NFKMLXResidencyBudget.verifyEachStageLoads(stages, plan: placement, budget: budget,
                                                       names: ["the text encoder", "the transformer"])
        let flux = NFKMLXFlux3(
            resident: placement.holdsStagesResident,
            loadTextEncoder: {
                let decoder = try NFKMLXQwen3VL.decoder(directoryURL: encoderDirectory, precision: .checkpoint,
                                                        residency: .resident, streams: false)
                return NFKMLXFlux3TextEncoder(decoder: decoder, layers: sampler.layers,
                                              padMultiple: sampler.padMultiple, maxLength: sampler.maxTokens,
                                              padId: padId)
            },
            loadPipeline: {
                let transformer = NFKMLXFlux3TransformerNet(configuration)
                try NFKMLXFlux3TransformerNet.loadWeights(into: transformer, from: transformerDirectory,
                                                          precision: .checkpoint)
                try NFKMLXDiTAdapters.hold(adapters, in: transformer)
                let autoencoder = NFKMLXSDAutoencoder(configuration: .flux2)
                try NFKMLXStableDiffusionModels.loadVAEWeights(
                    into: autoencoder, from: vaeDirectory.appendingPathComponent("diffusion_pytorch_model.safetensors"),
                    precision: .checkpoint)
                return NFKMLXFlux3Pipeline(
                    transformer: transformer, autoencoder: autoencoder,
                    codec: try NFKMLXFlux2LatentCodec.codec(fromReleaseDirectory: vaeDirectory, precision: .checkpoint),
                    alpha: sampler.alpha, imageRopeScale: sampler.imageRopeScale)
            },
            tokenizer: tokenizer, chatTemplate: template, isFlowMap: configuration.flowMap, steps: sampler.steps,
            guidance: sampler.guidance ?? 1, alpha: sampler.alpha, imageRopeScale: sampler.imageRopeScale)
        flux.adapterStrengths = adapters.map(\.strength)
        if placement.holdsStagesResident {
            try flux.loadResident()
        }
        return flux
    }

    /// The release's chat template: `chat_template.jinja`, or the `chat_template` of `chat_template.json`.
    static func chatTemplate(inDirectory directory: URL) -> String? {
        if let jinja = try? String(contentsOf: directory.appendingPathComponent("chat_template.jinja"), encoding: .utf8) {
            return jinja
        }
        let json = (try? Data(contentsOf: directory.appendingPathComponent("chat_template.json")))
            .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
        return json?["chat_template"] as? String
    }

    /// The component folders ``flux3(directoryURL:)`` reads, as a download fetches them.
    static let releaseComponents = [
        NFKMLXReleaseComponent(required: ["config.json"], optional: ["modular_model_index.json", "LICENSE.md"]),
        NFKMLXReleaseComponent(required: ["transformer/config.json"],
                               weights: ["transformer/diffusion_pytorch_model.safetensors.index.json",
                                         "transformer/diffusion_pytorch_model.safetensors"]),
        NFKMLXReleaseComponent(required: ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"]),
        NFKMLXReleaseComponent(required: ["text_encoder/config.json", "text_encoder/tokenizer.json",
                                          "text_encoder/tokenizer_config.json"],
                               optional: ["text_encoder/chat_template.json", "text_encoder/chat_template.jinja",
                                          "text_encoder/vocab.json", "text_encoder/merges.txt",
                                          "text_encoder/generation_config.json"],
                               weights: ["text_encoder/model.safetensors.index.json", "text_encoder/model.safetensors"]),
    ]

    static func releaseDirectory(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> URL {
        try NFKMLXReleaseDownload.directory(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL,
                                            components: releaseComponents)
    }

    /// Downloads a FLUX 3 Image Klein release and assembles the model.
    ///
    /// @discussion The download is the transformer (11.1 GB), the autoencoder, the Qwen3-VL 4B text encoder
    /// (8.9 GB), and the release's root `config.json`. `black-forest-labs/flux-3-image-klein` and
    /// `-base` are gated under the FLUX Kommunity License: the caller accepts it on Hugging Face and sets
    /// `NFKHFHub.defaultAccessToken` before the first download. The call blocks on the network.
    @objc(flux3WithRepo:revision:cacheDirectoryURL:error:)
    public static func flux3(repo: String, revision: String?, cacheDirectoryURL: URL?) throws -> NFKMLXFlux3 {
        try flux3(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: .automatic)
    }

    /// ``flux3(repo:revision:cacheDirectoryURL:)`` held as `residency` says.
    @objc(flux3WithRepo:revision:cacheDirectoryURL:residency:error:)
    public static func flux3(repo: String, revision: String?, cacheDirectoryURL: URL?,
                             residency: NFKMLXResidency) throws -> NFKMLXFlux3 {
        try NFKMLXBuildHolds.keeping {
            try flux3(directoryURL: try releaseDirectory(repo: repo, revision: revision,
                                                         cacheDirectoryURL: cacheDirectoryURL),
                      residency: residency)
        }
    }

    /// The asynchronous form of ``flux3(repo:revision:cacheDirectoryURL:)``. The handler runs on a background
    /// queue.
    @objc(flux3WithRepo:revision:cacheDirectoryURL:completionHandler:)
    public static func flux3(repo: String, revision: String?, cacheDirectoryURL: URL?,
                             completionHandler: @escaping (NFKMLXFlux3?, Error?) -> Void) {
        flux3(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: .automatic,
              completionHandler: completionHandler)
    }

    /// The asynchronous form of ``flux3(repo:revision:cacheDirectoryURL:residency:)``.
    @objc(flux3WithRepo:revision:cacheDirectoryURL:residency:completionHandler:)
    public static func flux3(repo: String, revision: String?, cacheDirectoryURL: URL?, residency: NFKMLXResidency,
                             completionHandler: @escaping (NFKMLXFlux3?, Error?) -> Void) {
        NFKMLXReleaseDownload.asyncValue(completionHandler) {
            try flux3(repo: repo, revision: revision, cacheDirectoryURL: cacheDirectoryURL, residency: residency)
        }
    }

    /// The prompt as the release's chat template renders it, a single user message with the generation
    /// prompt, tokenized.
    public func tokens(forPrompt prompt: String) throws -> [Int] {
        guard let chatTemplate else {
            return tokenizer.encode(prompt).map(\.intValue)
        }
        let text = try NFKMLXChatTemplateRenderer.render(
            chatTemplate, messages: [["role": "user", "content": prompt]], addGenerationPrompt: true, variables: [:])
        return tokenizer.encode(text).map(\.intValue)
    }

    /// The conditioning for a prompt, without upsampling. A staged release loads the text encoder for the call.
    public func encode(prompt: String) throws -> MLXArray {
        let tokens = try tokens(forPrompt: prompt)
        return try staging.with(textEncoderStage) { [$0.encode(tokens: tokens)] }[0]
    }

    /// The caption the transformer is conditioned on: the upsampler's answer, with the boxes re-imposed,
    /// where an upsampler is set; otherwise the prompt, followed by the box table on the 0–1000 canvas
    /// where there are boxes, which is the caption format the transformer reads.
    func caption(for prompt: String, boxes: [NFKMLXFlux3Box], references: [Any]) throws -> String {
        let (task, text, locked) = try NFKMLXFlux3Layout.plan(prompt: prompt, boxes: boxes,
                                                               referenceCount: references.count)
        guard let promptUpsampler else {
            guard let locked else { return prompt }
            return "\(prompt.trimmingCharacters(in: .whitespacesAndNewlines)) \(NFKMLXFlux3Layout.json(locked))"
        }
        defer { promptUpsampler.releaseResources() }
        let answer = try promptUpsampler.upsampledPrompt(task: task, text: text, references: references)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !answer.isEmpty else { throw NFKMLXError.noOutput }
        guard let locked else { return answer }
        return NFKMLXFlux3Layout.reconcile(answer, locked: locked)
    }

    /// Generates an image, `[1, H, W, 3]` in `[0, 1]`.
    ///
    /// @discussion `width` and `height` are pixels and multiples of 16. `references` are `[1, H, W, 3]` images
    /// in `[0, 1]`, up to 10, each center-cropped to multiples of 16; `referenceImages` are the same images as
    /// the upsampler receives them (a `CGImage` or `MTLTexture` each), or empty. `boxes` place elements on the
    /// image. The base release guides against `negativePrompt`, empty by default; the flow map ignores it.
    public func image(forPrompt prompt: String, negativePrompt: String? = nil, width: Int = 1024,
                      height: Int = 1024, seed: UInt64 = 0, references: [MLXArray] = [],
                      referenceImages: [Any] = [], boxes: [NFKMLXFlux3Box] = []) throws -> MLXArray {
        guard references.count <= 10 else {
            throw NFKMLXError.unsupportedConfiguration("FLUX 3 Image Klein takes at most 10 reference images")
        }
        guard width % 16 == 0, height % 16 == 0, width > 0, height > 0 else {
            throw NFKMLXError.unsupportedConfiguration("width and height are positive multiples of 16")
        }
        return try staging.exclusively {
            let caption = try caption(for: prompt, boxes: boxes, references: referenceImages)
            lastEncodedPrompt = caption
            let guides = !isFlowMap && guidance > 1
            let texts = guides ? [caption, negativePrompt ?? ""] : [caption]
            let tokens = try texts.map { try self.tokens(forPrompt: $0) }
            let embeds = try staging.with(textEncoderStage) { encoder in tokens.map { encoder.encode(tokens: $0) } }
            return try staging.with(pipelineStage) { pipeline in
                pipeline.alpha = alpha
                let latents = references.map { pipeline.encodedMean(Self.cropped($0) * 2 - 1) }
                return pipeline.generate(promptEmbeds: embeds[0], negativeEmbeds: guides ? embeds[1] : nil,
                                         latentHeight: height / 16, latentWidth: width / 16, steps: steps,
                                         guidanceScale: guidance, seed: seed, references: latents)
            }
        }
    }

    /// An image center-cropped to multiples of 16 on each side, as the reference preprocesses a reference.
    static func cropped(_ image: MLXArray) -> MLXArray {
        let height = image.dim(1) / 16 * 16, width = image.dim(2) / 16 * 16
        let top = (image.dim(1) - height) / 2, left = (image.dim(2) - width) / 2
        return image[0..., top ..< (top + height), left ..< (left + width), 0...]
    }

    /// Generates an image for `prompt` and returns it as a `CGImage`.
    @objc(imageForPrompt:negativePrompt:width:height:seed:error:)
    public func cgImage(forPrompt prompt: String, negativePrompt: String?, width: Int, height: Int,
                        seed: UInt64) throws -> CGImage {
        try cgImage(forPrompt: prompt, negativePrompt: negativePrompt, references: [], boxes: [], width: width,
                    height: height, seed: seed)
    }

    /// Generates an image conditioned on `references` and placed by `boxes`, and returns it as a `CGImage`.
    ///
    /// @discussion Each reference is a `CGImage` or an `MTLTexture`; Objective-C passes a `CGImageRef` as
    /// `(__bridge id)image`. A reference larger than 4096 × 4096 pixels in area is scaled down to that area
    /// first, as the reference preprocesses one.
    @objc(imageForPrompt:negativePrompt:references:boxes:width:height:seed:error:)
    public func cgImage(forPrompt prompt: String, negativePrompt: String?, references: [Any],
                        boxes: [NFKMLXFlux3Box], width: Int, height: Int, seed: UInt64) throws -> CGImage {
        let arrays = try references.map { try Self.pixels($0) }
        let array = try image(forPrompt: prompt, negativePrompt: negativePrompt, width: width, height: height,
                              seed: seed, references: arrays, referenceImages: references, boxes: boxes)
        return try NFKMLXImageBridge.cgImage(from: array[0], options: NFKMLXImageOptions())
    }

    /// An image as `[1, H, W, 3]` in `[0, 1]`, scaled down to 4096 × 4096 pixels of area where it is larger.
    static func pixels(_ image: Any) throws -> MLXArray {
        let rgb = try NFKMLXImageBridge.tensor(from: image, channels: 3, colorSpace: CGColorSpaceCreateDeviceRGB())
        let (height, width) = (rgb.dim(0), rgb.dim(1))
        let batched = rgb.reshaped([1, height, width, 3])
        let area = Double(height * width), limit = 4096.0 * 4096.0
        guard area > limit else { return batched }
        let scale = (limit / area).squareRoot()
        return NFKMLXResample.resizeBilinear(batched, height: Int(Double(height) * scale),
                                             width: Int(Double(width) * scale))
    }
}
