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
/// request, already carrying the box table for a `_bbox` task; an edit's user turn sets it in the release's
/// scaffold after the reference images. `references` are the reference images, each a `CGImage` or an
/// `MTLTexture`. Introduced in InferKit 0.4.0.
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

/// A JSON value with object keys in their written order, read as Python's `json.loads` reads it and written
/// as `json.dumps(…, ensure_ascii=False)` writes it.
enum NFKMLXFlux3JSON: Equatable {
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([NFKMLXFlux3JSON])
    case object([(key: String, value: NFKMLXFlux3JSON)])

    static func == (lhs: NFKMLXFlux3JSON, rhs: NFKMLXFlux3JSON) -> Bool { lhs.dumped == rhs.dumped }

    /// The value of `key` in an object, the last where the key repeats, as Python's dictionary keeps it.
    subscript(key: String) -> NFKMLXFlux3JSON? {
        guard case .object(let pairs) = self else { return nil }
        return pairs.last { $0.key == key }?.value
    }

    var stringValue: String? {
        if case .string(let text) = self { return text }
        return nil
    }

    var number: Double? {
        switch self {
        case .int(let value): return Double(value)
        case .double(let value): return value
        default: return nil
        }
    }

    /// Python's truth value.
    var isTruthy: Bool {
        switch self {
        case .null: return false
        case .bool(let value): return value
        case .int(let value): return value != 0
        case .double(let value): return value != 0
        case .string(let text): return !text.isEmpty
        case .array(let items): return !items.isEmpty
        case .object(let pairs): return !pairs.isEmpty
        }
    }

    /// The value as `json.dumps(…, ensure_ascii=False)` writes it.
    var dumped: String {
        switch self {
        case .null: return "null"
        case .bool(let value): return value ? "true" : "false"
        case .int(let value): return String(value)
        case .double(let value): return Self.pythonRepr(value)
        case .string(let text): return Self.quoted(text)
        case .array(let items): return "[" + items.map(\.dumped).joined(separator: ", ") + "]"
        case .object(let pairs):
            return "{" + pairs.map { Self.quoted($0.key) + ": " + $0.value.dumped }.joined(separator: ", ") + "}"
        }
    }

    /// Python's `repr` of a float: the shortest round-tripping digits, with `.0` on an integral value below
    /// 1e16 and the exponent written `e+XX` / `e-XX` with at least two digits.
    static func pythonRepr(_ value: Double) -> String {
        if value.isNaN { return "NaN" }
        if value.isInfinite { return value > 0 ? "Infinity" : "-Infinity" }
        var text = "\(value)"
        if let e = text.firstIndex(where: { $0 == "e" || $0 == "E" }) {
            var mantissa = String(text[..<e])
            var exponent = String(text[text.index(after: e)...])
            if mantissa.hasSuffix(".0") { mantissa.removeLast(2) }
            let negative = exponent.hasPrefix("-")
            exponent = exponent.trimmingCharacters(in: CharacterSet(charactersIn: "+-"))
            if exponent.count < 2 { exponent = "0" + exponent }
            text = mantissa + "e" + (negative ? "-" : "+") + exponent
        }
        return text
    }

    static func quoted(_ text: String) -> String {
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

    /// The JSON document `text`, or nil where `json.loads` would refuse it: one value with only whitespace
    /// around it.
    static func parse(_ text: Substring) -> NFKMLXFlux3JSON? {
        var parser = Parser(scalars: Array(text.unicodeScalars))
        guard let value = parser.value() else { return nil }
        parser.skipWhitespace()
        return parser.index == parser.scalars.count ? value : nil
    }

    private struct Parser {
        let scalars: [Unicode.Scalar]
        var index = 0

        init(scalars: [Unicode.Scalar]) { self.scalars = scalars }

        mutating func skipWhitespace() {
            while index < scalars.count, [" ", "\t", "\n", "\r"].contains(scalars[index]) { index += 1 }
        }

        mutating func literal(_ word: String) -> Bool {
            let word = Array(word.unicodeScalars)
            guard index + word.count <= scalars.count, Array(scalars[index ..< index + word.count]) == word else {
                return false
            }
            index += word.count
            return true
        }

        mutating func value() -> NFKMLXFlux3JSON? {
            skipWhitespace()
            guard index < scalars.count else { return nil }
            switch scalars[index] {
            case "{": return object()
            case "[": return array()
            case "\"": return string().map { .string($0) }
            case "t": return literal("true") ? .bool(true) : nil
            case "f": return literal("false") ? .bool(false) : nil
            case "n": return literal("null") ? .null : nil
            case "N": return literal("NaN") ? .double(.nan) : nil
            case "I": return literal("Infinity") ? .double(.infinity) : nil
            default: return number()
            }
        }

        mutating func object() -> NFKMLXFlux3JSON? {
            index += 1
            var pairs = [(key: String, value: NFKMLXFlux3JSON)]()
            skipWhitespace()
            if index < scalars.count, scalars[index] == "}" {
                index += 1
                return .object(pairs)
            }
            while true {
                skipWhitespace()
                guard index < scalars.count, scalars[index] == "\"", let key = string() else { return nil }
                skipWhitespace()
                guard index < scalars.count, scalars[index] == ":" else { return nil }
                index += 1
                guard let item = value() else { return nil }
                pairs.append((key, item))
                skipWhitespace()
                guard index < scalars.count else { return nil }
                if scalars[index] == "," { index += 1; continue }
                if scalars[index] == "}" { index += 1; return .object(pairs) }
                return nil
            }
        }

        mutating func array() -> NFKMLXFlux3JSON? {
            index += 1
            var items = [NFKMLXFlux3JSON]()
            skipWhitespace()
            if index < scalars.count, scalars[index] == "]" {
                index += 1
                return .array(items)
            }
            while true {
                guard let item = value() else { return nil }
                items.append(item)
                skipWhitespace()
                guard index < scalars.count else { return nil }
                if scalars[index] == "," { index += 1; continue }
                if scalars[index] == "]" { index += 1; return .array(items) }
                return nil
            }
        }

        mutating func string() -> String? {
            index += 1
            var out = String.UnicodeScalarView()
            var pendingHigh: UInt32?
            while index < scalars.count {
                let scalar = scalars[index]
                index += 1
                if scalar == "\"" { return pendingHigh == nil ? String(out) : String(out) + "\u{FFFD}" }
                if scalar.value < 0x20 { return nil }
                guard scalar == "\\" else { out.append(scalar); continue }
                guard index < scalars.count else { return nil }
                let escape = scalars[index]
                index += 1
                switch escape {
                case "\"": out.append("\"")
                case "\\": out.append("\\")
                case "/": out.append("/")
                case "b": out.append("\u{8}")
                case "f": out.append("\u{c}")
                case "n": out.append("\n")
                case "r": out.append("\r")
                case "t": out.append("\t")
                case "u":
                    guard index + 4 <= scalars.count,
                          let code = UInt32(String(String.UnicodeScalarView(scalars[index ..< index + 4])), radix: 16)
                    else { return nil }
                    index += 4
                    if (0xD800 ..< 0xDC00).contains(code) {
                        pendingHigh = code
                        if index + 6 <= scalars.count, scalars[index] == "\\", scalars[index + 1] == "u",
                           let low = UInt32(String(String.UnicodeScalarView(scalars[index + 2 ..< index + 6])), radix: 16),
                           (0xDC00 ..< 0xE000).contains(low) {
                            index += 6
                            pendingHigh = nil
                            out.append(Unicode.Scalar(0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00))!)
                        } else {
                            pendingHigh = nil
                            out.append("\u{FFFD}")
                        }
                    } else {
                        out.append(Unicode.Scalar(code) ?? "\u{FFFD}")
                    }
                default: return nil
                }
            }
            return nil
        }

        mutating func number() -> NFKMLXFlux3JSON? {
            let start = index
            if index < scalars.count, scalars[index] == "-" {
                index += 1
                if literal("Infinity") { return .double(-.infinity) }
            }
            var isFloat = false
            while index < scalars.count {
                let scalar = scalars[index]
                if ("0" ... "9").contains(scalar) || scalar == "+" || scalar == "-" {
                    index += 1
                } else if scalar == "." || scalar == "e" || scalar == "E" {
                    isFloat = true
                    index += 1
                } else {
                    break
                }
            }
            let text = String(String.UnicodeScalarView(scalars[start ..< index]))
            guard !text.isEmpty, text != "-" else { return nil }
            if !isFloat, let value = Int(text) { return .int(value) }
            return Double(text).map { .double($0) }
        }
    }
}

/// The box table on the upsampler's 0–1000 canvas, and its reconciliation with an upsampler's answer, as Black
/// Forest Labs' layout mode reads them.
enum NFKMLXFlux3Layout {
    static let scale = 1000.0

    /// A box on the canvas, each coordinate clamped to 0…1, scaled, and rounded half to even as Python's
    /// `round` does; nil for an absent or empty box.
    static func canvas(_ box: [NSNumber]?) throws -> [Int]? {
        guard let box, !box.isEmpty else { return nil }
        guard box.count == 4 else {
            throw NFKMLXError.unsupportedConfiguration("a box is [y_min, x_min, y_max, x_max], got \(box.count) values")
        }
        return box.map { Int((max(0, min(1, $0.doubleValue)) * scale).rounded(.toNearestOrEven)) }
    }

    private static func canvasValue(_ box: [NSNumber]?) throws -> NFKMLXFlux3JSON {
        try canvas(box).map { .array($0.map { .int($0) }) } ?? .null
    }

    /// The rows the upsampler reads, in the reference's key order.
    static func rows(_ boxes: [NFKMLXFlux3Box]) throws -> [NFKMLXFlux3JSON] {
        try boxes.enumerated().map { index, box in
            let identifier = NFKMLXFlux3JSON.string(box.identifier.isEmpty ? "obj_\(index + 1)" : box.identifier)
            if let bbox = box.bbox, !bbox.isEmpty {
                return .object([("id", identifier), ("bbox", try canvasValue(bbox)), ("desc", .string(box.desc))])
            }
            guard box.source?.isEmpty == false || box.target?.isEmpty == false else {
                throw NFKMLXError.unsupportedConfiguration("box \(index) has neither bbox nor source/target")
            }
            return .object([("id", identifier), ("from", .string(box.origin ?? "")),
                            ("src_bbox", try canvasValue(box.source)), ("tgt_bbox", try canvasValue(box.target)),
                            ("desc", .string(box.desc))])
        }
    }

    static func json(_ rows: [NFKMLXFlux3JSON]) -> String {
        NFKMLXFlux3JSON.array(rows).dumped
    }

    /// The user turn of a `_bbox` request.
    static func upsamplingInput(prompt: String, rows: [NFKMLXFlux3JSON]) -> String {
        "ORIGINAL PROMPT:\n\(prompt.trimmingCharacters(in: .whitespacesAndNewlines))\n\n"
            + "LOCKED BOUNDING-BOX ANNOTATIONS ([y_min, x_min, y_max, x_max] on a 0-1000 canvas, with (0, 0) at "
            + "the top-left). This is an authoritative JSON list of dictionaries; preserve every supplied identity, "
            + "provenance value, null, and coordinate exactly:\n\(json(rows))"
    }

    static let identifierPattern = try! NSRegularExpression(pattern: "^[A-Za-z][A-Za-z0-9_]*$")

    static func isIdentifier(_ text: String) -> Bool {
        identifierPattern.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)) != nil
    }

    /// The caption and the rows of a text ending in a JSON list: the last `[` from which the rest parses as a
    /// list.
    static func split(_ text: String) -> (caption: String, rows: [NFKMLXFlux3JSON]?) {
        var index = text.endIndex
        while index > text.startIndex {
            index = text.index(before: index)
            guard text[index] == "[", case .array(let rows)? = NFKMLXFlux3JSON.parse(text[index...]) else { continue }
            return (rstrip(text[..<index]), rows)
        }
        return (text.trimmingCharacters(in: .whitespacesAndNewlines), nil)
    }

    private static func rstrip(_ text: Substring) -> String {
        var end = text.endIndex
        while end > text.startIndex, text[text.index(before: end)].isWhitespace {
            end = text.index(before: end)
        }
        return String(text[..<end])
    }

    /// The prompt and its rows where the prompt already carries boxes on the canvas: a caption followed by its
    /// box table, or the upsampler's own input. A trailing list that is not all box rows is no box table.
    static func detect(_ prompt: String) -> (prompt: String, rows: [NFKMLXFlux3JSON])? {
        let (text, rows) = split(prompt)
        guard let rows, !rows.isEmpty, rows.allSatisfy({ row in
            guard let identifier = row["id"]?.stringValue, isIdentifier(identifier) else { return false }
            return ["bbox", "src_bbox", "tgt_bbox"].contains { validBox(row[$0]) != nil }
        }) else { return nil }
        let header = "ORIGINAL PROMPT:\n"
        if text.hasPrefix(header), let range = text.range(of: "\n\nLOCKED BOUNDING-BOX ANNOTATIONS ") {
            return (String(text[text.index(text.startIndex, offsetBy: header.count) ..< range.lowerBound]), rows)
        }
        return (text, rows)
    }

    /// Whether a prompt is a finished upsampler answer, its box table cited in full as `<id>` in the caption.
    static func isFinished(_ prompt: String) -> Bool {
        guard let (caption, rows) = detect(prompt) else { return false }
        return rows.allSatisfy { caption.contains("<\($0["id"]?.stringValue ?? "")>") }
    }

    /// The task, user turn, and locked rows of a request. Supplied boxes win; otherwise boxes the prompt
    /// carries switch the request to the layout mode.
    static func plan(prompt: String, boxes: [NFKMLXFlux3Box], referenceCount: Int) throws
        -> (task: String, text: String, locked: [NFKMLXFlux3JSON]?) {
        let task = referenceCount > 0 ? "i2i" : "t2i"
        var prompt = prompt
        let locked: [NFKMLXFlux3JSON]
        if !boxes.isEmpty {
            locked = try rows(boxes)
        } else if let found = detect(prompt) {
            (prompt, locked) = found
        } else {
            return (task, prompt, nil)
        }
        return (task + "_bbox", upsamplingInput(prompt: prompt, rows: locked), locked)
    }

    /// A box on the 0–1000 canvas as written, or nil where it is not one.
    static func validBox(_ value: NFKMLXFlux3JSON?) -> [Double]? {
        guard case .array(let items)? = value, items.count == 4 else { return nil }
        let numbers = items.compactMap(\.number)
        guard numbers.count == 4, numbers.allSatisfy(\.isFinite) else { return nil }
        let (y1, x1, y2, x2) = (numbers[0], numbers[1], numbers[2], numbers[3])
        guard y1 >= 0, x1 >= 0, y2 > y1, x2 > x1, y2 <= scale, x2 <= scale, numbers.max()! > 1 else { return nil }
        return numbers
    }

    /// A row the upsampler added, kept only where its identifier is cited as `<id>` and it is well formed.
    static func validAdded(_ row: NFKMLXFlux3JSON, caption: String) -> NFKMLXFlux3JSON? {
        guard case .object = row, let identifier = row["id"]?.stringValue, isIdentifier(identifier),
              caption.contains("<\(identifier)>"), let desc = row["desc"]?.stringValue else { return nil }
        let trimmed = desc.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if validBox(row["bbox"]) != nil, let box = row["bbox"] {
            return .object([("id", .string(identifier)), ("bbox", box), ("desc", .string(trimmed))])
        }
        let source = row["src_bbox"].flatMap { $0 == .null ? nil : $0 }
        let target = row["tgt_bbox"].flatMap { $0 == .null ? nil : $0 }
        let sourceValid = validBox(source) != nil, targetValid = validBox(target) != nil
        guard let origin = row["from"]?.stringValue,
              origin.range(of: "^(ref_image_\\d+|target)$", options: .regularExpression) != nil,
              source == nil || sourceValid, target == nil || targetValid, sourceValid || targetValid,
              (origin == "target") != sourceValid else { return nil }
        return .object([("id", .string(identifier)), ("from", .string(origin)),
                        ("src_bbox", sourceValid ? source! : .null), ("tgt_bbox", targetValid ? target! : .null),
                        ("desc", .string(trimmed))])
    }

    static func iou(_ a: [Double], _ b: [Double]) -> Double {
        let inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return union > 0 ? inter / union : 0
    }

    /// The first truthy of `keys` in `row`, as Python's `a or b or c` picks it.
    private static func firstTruthy(_ row: NFKMLXFlux3JSON, _ keys: [String]) -> NFKMLXFlux3JSON? {
        keys.lazy.compactMap { row[$0] }.first { $0.isTruthy }
    }

    /// `row` with `key` set to `value`, in the key's place as a Python dictionary keeps it.
    private static func replacing(_ row: NFKMLXFlux3JSON, key: String, with value: NFKMLXFlux3JSON) -> NFKMLXFlux3JSON {
        guard case .object(var pairs) = row else { return row }
        guard let index = pairs.firstIndex(where: { $0.key == key }) else {
            return .object(pairs + [(key, value)])
        }
        pairs[index].value = value
        return .object(pairs.enumerated().filter { $0.offset == index || $0.element.key != key }.map(\.element))
    }

    /// The upsampler's answer with the locked boxes re-imposed: a row re-planning a locked box under its own
    /// identifier (IoU at least 0.9) takes the locked identifier in the rows and in the caption's citations;
    /// the locked rows follow verbatim with the upsampler's description; the upsampler's own valid rows
    /// follow them.
    static func reconcile(_ answer: String, locked: [NFKMLXFlux3JSON]) -> String {
        var (caption, parsed) = split(answer)
        var rows = parsed ?? []
        let lockedIds = Set(locked.compactMap { $0["id"]?.stringValue })
        let rowIds = Set(rows.compactMap { $0["id"]?.stringValue })
        var renamed = [(old: String, new: String)]()
        for lock in locked {
            guard let lockId = lock["id"]?.stringValue, !rowIds.contains(lockId),
                  let lockBox = firstTruthy(lock, ["bbox", "tgt_bbox", "src_bbox"]),
                  case .array(let lockItems) = lockBox else { continue }
            let lockNumbers = lockItems.compactMap(\.number)
            guard lockNumbers.count == 4 else { continue }
            for row in rows {
                guard case .object = row, let rowId = row["id"]?.stringValue else { continue }
                if renamed.contains(where: { $0.old == rowId }) || lockedIds.contains(rowId) { continue }
                if let box = validBox(firstTruthy(row, ["bbox", "tgt_bbox", "src_bbox"])),
                   iou(box, lockNumbers) >= 0.9 {
                    renamed.append((rowId, lockId))
                    break
                }
            }
        }
        rows = rows.map { row in
            guard let rowId = row["id"]?.stringValue, let rename = renamed.first(where: { $0.old == rowId }) else {
                return row
            }
            return replacing(row, key: "id", with: .string(rename.new))
        }
        for rename in renamed {
            caption = caption.replacingOccurrences(of: "<\(rename.old)>", with: "<\(rename.new)>")
        }
        var byId = [String: NFKMLXFlux3JSON]()
        for row in rows {
            if case .object = row, let rowId = row["id"]?.stringValue {
                byId[rowId] = row
            }
        }
        var out = locked.map { lock -> NFKMLXFlux3JSON in
            let desc = lock["id"]?.stringValue.flatMap { byId[$0]?["desc"]?.stringValue }?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let chosen = desc.flatMap { $0.isEmpty ? nil : $0 } ?? lock["desc"]?.stringValue ?? ""
            return replacing(lock, key: "desc", with: .string(chosen))
        }
        for row in rows {
            guard let added = validAdded(row, caption: caption) else { continue }
            let addedId = added["id"]?.stringValue
            if !out.contains(where: { $0["id"]?.stringValue == addedId }) {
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

    /// The bits the transformer's linear layers are packed to; 0 where they hold the release's values.
    /// Introduced in InferKit 0.4.0.
    @objc public internal(set) var quantizationBits = 0

    /// How many transformer blocks the model leaves in the release, read in their turn on every step; 0 where
    /// every block is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedLayerCount = 0

    /// The bytes each transformer pass reads from the release for the streamed blocks; 0 where every block is
    /// held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedBytesPerPass = 0

    /// How many Qwen3-VL layers the text encoder leaves in the release, read in their turn on every prompt; 0
    /// where every layer is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedTextEncoderLayerCount = 0

    /// The bytes each prompt's encoder pass reads from the release for the streamed layers; 0 where every
    /// layer is held. Introduced in InferKit 0.4.0.
    @objc public internal(set) var streamedTextEncoderBytesPerPass = 0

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
    /// transformer and the 8.9 GB encoder stage on a 32 GB machine. Where a stage does not fit on its own,
    /// ``NFKMLXResidency/automatic`` and ``NFKMLXResidency/streamed`` hold its first layers that fit and read
    /// the others from the release on every pass: the transformer's blocks in the order a pass runs them
    /// (``streamedLayerCount``), and the encoder's layers on every prompt (``streamedTextEncoderLayerCount``).
    @objc(flux3WithDirectoryURL:residency:error:)
    public static func flux3(directoryURL: URL, residency: NFKMLXResidency) throws -> NFKMLXFlux3 {
        try flux3(directoryURL: directoryURL, residency: residency, adapters: [])
    }

    /// Assembles the model holding it as `residency` says, the transformer at `precision`, and its linear
    /// layers packed to `quantizationBits` (2 to 8; 0 packs nothing) in groups of 64 as they are read.
    ///
    /// @discussion ``NFKMLXWeightPrecision/checkpoint`` runs the transformer at the release's bfloat16 and
    /// ``NFKMLXWeightPrecision/float32`` widens it to 22 GB. A packed transformer holds every block, so only
    /// the text encoder streams. The text encoder and the autoencoder load as stored at every setting.
    /// Introduced in InferKit 0.4.0.
    @objc(flux3WithDirectoryURL:residency:precision:quantizationBits:error:)
    public static func flux3(directoryURL: URL, residency: NFKMLXResidency, precision: NFKMLXWeightPrecision,
                             quantizationBits: Int) throws -> NFKMLXFlux3 {
        try flux3(directoryURL: directoryURL, residency: residency, adapters: [], precision: precision,
                  bits: quantizationBits == 0 ? nil : quantizationBits)
    }

    static func flux3(directoryURL: URL, residency: NFKMLXResidency, adapters: [(url: URL, strength: Float)],
                      precision: NFKMLXWeightPrecision = .checkpoint, bits: Int? = nil,
                      groupSize: Int = NFKMLXLoadOptions.defaultQuantizationGroupSize,
                      budget: Int? = nil) throws -> NFKMLXFlux3 {
        if let bits, !(2 ... 8).contains(bits) {
            throw NFKMLXError.unsupportedConfiguration("a FLUX 3 transformer packs to 2 to 8 bits, not \(bits)")
        }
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
        let encoderLoad = try Self.encoderLoad(directory: encoderDirectory, layers: sampler.layers)

        let adapterBytes = adapters.isEmpty ? 0 : NFKMLXDiTAdapters.heldBytes(
            adapters, dtype: precision == .float32 ? .float32 : try NFKMLXFlux.storedFloatingType(inDirectory: transformerDirectory))
        let placement = try plan(directoryURL: directoryURL, configuration: configuration, encoderLoad: encoderLoad,
                                 precision: precision, bits: bits, groupSize: groupSize,
                                 heldBesideTransformer: adapterBytes, residency: residency,
                                 budget: budget ?? NFKMLXResidencyBudget.current())
        let streamedEncoderLayers = placement.streamedTextEncoderLayers
        let streamedBlocks = placement.streamed
        let flux = NFKMLXFlux3(
            resident: placement.plan.holdsStagesResident,
            loadTextEncoder: {
                let decoder = try encoderLoad.decoder(directory: encoderDirectory, streamed: streamedEncoderLayers)
                let encoder = NFKMLXFlux3TextEncoder(decoder: decoder, layers: sampler.layers,
                                                     padMultiple: sampler.padMultiple, maxLength: sampler.maxTokens,
                                                     padId: padId)
                encoder.normalizesLastState = !encoderLoad.isTrimmed
                return encoder
            },
            loadPipeline: {
                let transformer = NFKMLXFlux3TransformerNet(configuration)
                try NFKMLXFlux3TransformerNet.loadWeights(into: transformer, from: transformerDirectory,
                                                          precision: precision, streamed: streamedBlocks, bits: bits,
                                                          groupSize: groupSize)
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
        flux.quantizationBits = bits ?? 0
        flux.streamedLayerCount = streamedBlocks.count
        flux.streamedBytesPerPass = placement.streamedBytesPerPass
        flux.streamedTextEncoderLayerCount = streamedEncoderLayers.count
        flux.streamedTextEncoderBytesPerPass = placement.streamedTextEncoderBytesPerPass
        if placement.plan.holdsStagesResident {
            try flux.loadResident()
        }
        return flux
    }

    /// How the Qwen3-VL text encoder loads from `directory` for a conditioning that reads `layers`.
    ///
    /// @discussion A dense encoder whose deepest read layer comes before its last runs only the layers up to
    /// that one: the decoder is built at that depth with no output projection, and the load reads those
    /// layers' tensors, the embedding, and the final norm. The states the conditioning reads are the same,
    /// since a layer's state depends only on the layers before it, and the last state built takes no final
    /// norm, as the reference's state at that index takes none. The release reads a 36-layer encoder at 4, 8,
    /// …, 32, so its last 4 layers stay in the release. A mixture-of-experts encoder loads whole.
    static func encoderLoad(directory: URL, layers: [Int]) throws -> NFKMLXFlux3EncoderLoad {
        let configuration = try NFKMLXQwen3VL.decoderConfiguration(directoryURL: directory)
        let base = NFKMLXQwen3VL.decoderModuleKey(outerPrefix: "", tied: configuration.tiesWordEmbeddings)
        let deepest = layers.max() ?? configuration.layerCount
        guard deepest < configuration.layerCount, !configuration.isMixtureOfExperts else {
            return NFKMLXFlux3EncoderLoad(configuration: configuration, moduleKey: base, isTrimmed: false)
        }
        var trimmed = configuration
        trimmed.layerCount = deepest
        trimmed.tiesWordEmbeddings = true
        return NFKMLXFlux3EncoderLoad(configuration: trimmed, moduleKey: { key in
            guard let name = base(key), !name.hasPrefix("lm_head.") else { return nil }
            if let layer = NFKMLXLanguage.streamedLayer(ofModuleKey: name)?.layer, layer >= deepest {
                return nil
            }
            return name
        }, isTrimmed: true)
    }

    /// How a FLUX 3 release's two stages are held under `residency` against `budget`, and the layers of each
    /// stage a load leaves in the release.
    ///
    /// @discussion The first stage is the text encoder as stored, the tensors `encoderLoad` reads, its decoder
    /// layers its repeated layers. The second is the transformer at `precision` (its linear layers packed to
    /// `bits` where given), the autoencoder, and `heldBesideTransformer` bytes (held adapters); an unpacked
    /// transformer's blocks are its repeated layers, and a packed one has none. A plan that streams stages
    /// them, so the two load in turn, and each stage's stream holds the layers the budget leaves room for
    /// beside that stage alone.
    static func plan(directoryURL: URL, configuration: NFKMLXFlux3Configuration, encoderLoad: NFKMLXFlux3EncoderLoad,
                     precision: NFKMLXWeightPrecision, bits: Int?, groupSize: Int, heldBesideTransformer: Int,
                     residency: NFKMLXResidency, budget: Int) throws -> NFKMLXFlux3Placement {
        let encoderDirectory = directoryURL.appendingPathComponent("text_encoder")
        let transformerDirectory = directoryURL.appendingPathComponent("transformer")
        let encoder = try NFKMLXLayerStream.footprint(
            directory: encoderDirectory, precision: .checkpoint, includes: { encoderLoad.moduleKey($0) != nil },
            layerOf: { encoderLoad.moduleKey($0).flatMap(NFKMLXLanguage.streamedLayer(ofModuleKey:))?.layer })
        let encoderStage = NFKMLXStageFootprint(bytes: encoder.bytes,
                                                layerBytes: encoderLoad.isMixture ? [] : encoder.layerBytes)
        let transformer = try bits.map {
            try NFKMLXFlux3TransformerNet.packedFootprint(directory: transformerDirectory, precision: precision,
                                                          bits: $0, groupSize: groupSize)
        } ?? NFKMLXFlux3TransformerNet.footprint(directory: transformerDirectory, configuration: configuration,
                                                 precision: precision)
        let pipelineStage = NFKMLXStageFootprint(
            bytes: transformer.bytes + (try NFKMLXReleaseWeights.weightBytes(inDirectory: directoryURL.appendingPathComponent("vae")))
                + heldBesideTransformer,
            layerBytes: transformer.layerBytes)
        let stages = [encoderStage, pipelineStage]
        let plan = try NFKMLXResidencyBudget.plan(stages, residency: residency, budget: budget)
        try NFKMLXResidencyBudget.verifyEachStageLoads(stages, plan: plan, budget: budget,
                                                       names: ["the text encoder", "the transformer"])
        let streamedEncoder = plan.streams(0) && !encoderStage.layerBytes.isEmpty
            ? Set(plan.heldLayers(0, of: encoderStage).upperBound ..< encoderStage.layerBytes.count) : []
        let streamed = plan.streams(1) && !pipelineStage.layerBytes.isEmpty
            ? Set(plan.heldLayers(1, of: pipelineStage).upperBound ..< pipelineStage.layerBytes.count) : []
        return NFKMLXFlux3Placement(
            plan: plan, streamed: streamed,
            streamedBytesPerPass: streamed.reduce(0) { $0 + transformer.layerBytes[$1] },
            streamedTextEncoderLayers: streamedEncoder,
            streamedTextEncoderBytesPerPass: streamedEncoder.reduce(0) { $0 + encoder.layerBytes[$1] })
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
        return try staging.with(textEncoderStage) { encoder -> [MLXArray] in
            let embeds = encoder.encode(tokens: tokens)
            try encoder.verifyStream()
            return [embeds]
        }[0]
    }

    /// The caption the transformer is conditioned on.
    ///
    /// @discussion A prompt that is already a finished upsampler answer (its box table cited in full) is used
    /// as it is. Otherwise, with an upsampler set, the caption is the upsampler's answer with the locked boxes
    /// re-imposed. Without one, it is the prompt, followed by the box table on the 0–1000 canvas where boxes
    /// are supplied, which is the caption format the transformer reads.
    func caption(for prompt: String, boxes: [NFKMLXFlux3Box], references: [Any]) throws -> String {
        let finished = boxes.isEmpty && NFKMLXFlux3Layout.isFinished(prompt)
        guard let promptUpsampler, !finished else {
            guard !boxes.isEmpty else { return prompt }
            let trimmed = prompt.replacingOccurrences(of: "\\s+$", with: "", options: .regularExpression)
            return "\(trimmed) \(NFKMLXFlux3Layout.json(try NFKMLXFlux3Layout.rows(boxes)))"
        }
        let (task, text, locked) = try NFKMLXFlux3Layout.plan(prompt: prompt, boxes: boxes,
                                                               referenceCount: references.count)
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
        try NFKMLXRunLimits.verify(steps: steps)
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
            let embeds = try staging.with(textEncoderStage) { encoder -> [MLXArray] in
                let embeds = tokens.map { encoder.encode(tokens: $0) }
                try encoder.verifyStream()
                return embeds
            }
            return try staging.with(pipelineStage) { pipeline in
                pipeline.alpha = alpha
                let latents = references.map { pipeline.encodedMean(Self.cropped($0) * 2 - 1) }
                let image = try pipeline.generate(promptEmbeds: embeds[0], negativeEmbeds: guides ? embeds[1] : nil,
                                                  latentHeight: height / 16, latentWidth: width / 16, steps: steps,
                                                  guidanceScale: guidance, seed: seed, references: latents)
                try pipeline.verifyStream()
                return image
            }
        }
    }

    /// The whitened latent tokens `[1, seq, 128]` of an image `[1, H, W, 3]` in `[-1, 1]`: the autoencoder's
    /// latent mode, patchified, whitened, and packed. A staged release loads the pipeline for the call.
    func encodedLatents(_ image: MLXArray) throws -> MLXArray {
        try staging.with(pipelineStage) { pipeline in [pipeline.codec.encode(latent: pipeline.encodedMean(image))] }[0]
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
        let rgb = try NFKMLXImageBridge.rgbTensor(from: image, opaque: .stored, colorSpace: CGColorSpaceCreateDeviceRGB())
        let (height, width) = (rgb.dim(0), rgb.dim(1))
        let batched = rgb.reshaped([1, height, width, 3])
        let area = Double(height * width), limit = 4096.0 * 4096.0
        guard area > limit else { return batched }
        let scale = (limit / area).squareRoot()
        return NFKMLXResample.resizeBilinear(batched, height: Int(Double(height) * scale),
                                             width: Int(Double(width) * scale))
    }
}

/// How the FLUX 3 text encoder loads: the decoder geometry it is built at, the module key of each release
/// tensor it reads (nil for one it skips), and whether it stops at the deepest layer the conditioning reads.
struct NFKMLXFlux3EncoderLoad {
    let configuration: NFKMLXLanguageConfiguration
    let moduleKey: (String) -> String?
    let isTrimmed: Bool

    var isMixture: Bool { configuration.isMixtureOfExperts }

    /// The decoder from `directory`, its `streamed` layers left in the release. A mixture loads whole through
    /// the Qwen3-VL loader.
    func decoder(directory: URL, streamed: Set<Int>) throws -> NFKMLXLanguageNet {
        guard !isMixture else {
            return try NFKMLXQwen3VL.decoder(directoryURL: directory, precision: .checkpoint, residency: .resident,
                                             streams: false)
        }
        let net = NFKMLXLanguageNet(configuration)
        try NFKMLXLanguage.loadStreamedWeights(into: net, fromDirectory: directory, precision: .checkpoint,
                                               streamed: streamed, moduleKey: moduleKey)
        return net
    }
}

/// How a FLUX 3 release is held: the residency plan of its two stages, and the layers of each that a load
/// leaves in the release.
struct NFKMLXFlux3Placement {
    let plan: NFKMLXResidencyPlan
    let streamed: Set<Int>
    let streamedBytesPerPass: Int
    let streamedTextEncoderLayers: Set<Int>
    let streamedTextEncoderBytesPerPass: Int
}
