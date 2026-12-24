//
//  NFKMLXToolCalling.swift
//  InferKitMLX
//
//  Tool calling on device: the declarations a request offers rendered into the release's chat
//  template, a tool conversation in the shape the templates read, and the calls read back out of the
//  reply in the syntax the release writes them in.
//

import Foundation
import InferKit

/// The syntax a release writes a tool call in, so the backend reads the calls out of its reply.
///
/// @discussion The families disagree, so this is a value the backend takes from the release's own
/// chat template through ``detected(inChatTemplate:)``: the template that renders a past call into
/// the prompt shows the syntax the model was trained to write. A caller that renders its own prompt
/// names the format under ``NFKMLXGenerationParameterKey/toolCallFormat``.
///
/// - ``hermes``: `<tool_call>{"name": …, "arguments": {…}}</tool_call>`, Qwen2.5, Qwen3, Qwen3-VL,
///   and Granite 4.
/// - ``qwenXML``: `<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`,
///   Qwen3.5, Qwen4, Qwen3-Coder, and Nemotron 3 Nano. A value is read by its parameter's schema type.
/// - ``gemma``: `<|tool_call>call:name{key:<|"|>value<|"|>}<tool_call|>`, Gemma 4.
/// - ``harmony``: a `commentary` message addressed `to=functions.name`, gpt-oss.
/// - ``deepSeek``: the `<｜tool▁call▁begin｜>` blocks of DeepSeek V3.
/// - ``dsml``: the `<｜DSML｜ calls>` blocks of DeepSeek V4.1, one `invoke` per call.
/// - ``mistral``: `[TOOL_CALLS]` followed by a JSON list, or by `name[ARGS]{…}`, Mistral Small 3 and
///   Pixtral 12B.
/// - ``granite``: `<|tool_call|>` followed by a JSON list, Granite 3.
/// - ``llama``: a bare `{"name": …, "parameters": {…}}` reply, Llama 3.1 and later.
/// - ``nemotron``: `<TOOLCALL>[{"name": …, "arguments": {…}}]</TOOLCALL>`, Nemotron Nano 2.
/// - ``phi``: `<|tool_call|>[{"name": …, "arguments": {…}}]<|/tool_call|>`, Phi-4-mini and
///   Phi-4-multimodal.
/// - ``functionGemma``: `<start_function_call>call:name{key:<escape>value<escape>}<end_function_call>`,
///   FunctionGemma.
/// - ``pythonic``: a Python list of calls, `[name(key="value", count=2)]`, the syntax InferKit's Gemma 3 tool
///   template asks for.
///
/// Introduced in InferKit 0.4.0.
@objc(NFKMLXToolCallFormat)
public final class NFKMLXToolCallFormat: NSObject, @unchecked Sendable {

    /// The format's name, which ``NFKMLXGenerationParameterKey/toolCallFormat`` takes.
    @objc public let name: String

    private init(_ name: String) {
        self.name = name
        super.init()
    }

    @objc public static let hermes = NFKMLXToolCallFormat("hermes")
    @objc public static let qwenXML = NFKMLXToolCallFormat("qwen-xml")
    @objc public static let gemma = NFKMLXToolCallFormat("gemma")
    @objc public static let harmony = NFKMLXToolCallFormat("harmony")
    @objc public static let deepSeek = NFKMLXToolCallFormat("deepseek")

    /// DeepSeek V4.1's syntax: one `<｜DSML｜ calls>` block holding an `invoke` element per call, each
    /// parameter an element of its own.
    ///
    /// @discussion A parameter marked `string="true"` is its text as written; one marked
    /// `string="false"` is JSON. Several calls in one block are parallel calls. The V4 spelling,
    /// `<｜DSML｜tool_calls>` with no space before the tag names, reads the same way. Introduced in
    /// InferKit 0.4.0.
    @objc public static let dsml = NFKMLXToolCallFormat("dsml")
    @objc public static let mistral = NFKMLXToolCallFormat("mistral")
    @objc public static let granite = NFKMLXToolCallFormat("granite")
    @objc public static let llama = NFKMLXToolCallFormat("llama")
    @objc public static let nemotron = NFKMLXToolCallFormat("nemotron")

    /// Phi-4-mini's syntax: one JSON list of `{"name": …, "arguments": {…}}` calls between
    /// `<|tool_call|>` and `<|/tool_call|>`, the release's own added tokens.
    ///
    /// @discussion The release's chat template renders no past call, so detection never returns it; the
    /// Phi-4-multimodal backend takes it by default. A call written in the OpenAI shape,
    /// `{"type": "function", "function": {…}}`, is read from its `function` object. A reply that holds no
    /// such span and lists its calls after `functools`, the form the Phi cookbook's Ollama template and
    /// vLLM's Phi-4-mini template instruct, is read from that list, with the text before it as the
    /// content. Introduced in InferKit 0.4.0.
    @objc public static let phi = NFKMLXToolCallFormat("phi")

    /// FunctionGemma's syntax: `<start_function_call>call:name{…}<end_function_call>`, each string value
    /// between two `<escape>` tokens and every other value written bare. Several calls in one reply are
    /// parallel calls. Introduced in InferKit 0.4.0.
    @objc public static let functionGemma = NFKMLXToolCallFormat("function-gemma")

    /// A Python list of calls, `[get_weather(city="Paris"), get_time(zone="CET")]`, each argument a keyword
    /// with a Python or JSON literal: a quoted string, a number, `True`/`False`/`None` or `true`/`false`/`null`,
    /// a list, or a dictionary.
    ///
    /// @discussion No release's template writes it, so detection never returns it. The Gemma 3 backend takes it
    /// with its built-in tool template, since Google publishes no tool syntax for Gemma 3. The text before the
    /// list is the content. Introduced in InferKit 0.4.0.
    @objc public static let pythonic = NFKMLXToolCallFormat("pythonic")

    static let all = [hermes, qwenXML, gemma, harmony, deepSeek, dsml, mistral, granite, llama, nemotron, phi,
                      functionGemma, pythonic]

    /// The format a release's chat template writes past calls in, or nil where it renders none.
    ///
    /// @discussion The more specific syntaxes are tested first: Qwen3.5's template writes
    /// `<tool_call>` around its XML, which alone would read as Hermes.
    @objc public static func detected(inChatTemplate template: String) -> NFKMLXToolCallFormat? {
        if template.contains("<function=") && template.contains("<parameter=") { return qwenXML }
        if template.contains("<|tool_call>") { return gemma }
        if template.contains("<start_function_call>") { return functionGemma }
        // gpt-oss writes the address in two pieces, `to=` and then `functions.` with the name.
        if template.contains("<|channel|>") && template.contains("functions.") { return harmony }
        if template.contains("tool▁call▁begin") { return deepSeek }
        if template.contains("｜DSML｜") { return dsml }
        if template.contains("[TOOL_CALLS]") { return mistral }
        if template.contains("<|tool_call|>") { return granite }
        if template.contains("<TOOLCALL>") { return nemotron }
        if template.contains("<tool_call>") { return hermes }
        if template.contains("<|python_tag|>") { return llama }
        // Llama 3.2's small releases drop `<|python_tag|>` and write a past call as a bare JSON reply.
        if template.contains(#""parameters": "#) && template.contains(#"{"name": ""#) { return llama }
        return nil
    }

    /// The format a request names, `.some(nil)` for `"none"`, or nil where the value names nothing.
    static func named(_ value: Any) -> NFKMLXToolCallFormat?? {
        guard let name = (value as? String)?.lowercased() else { return nil }
        if name == "none" { return .some(nil) }
        return all.first { $0.name == name }.map { .some($0) }
    }

    /// The format a request states under ``NFKMLXGenerationParameterKey/toolCallFormat``, `.some(nil)` for
    /// `"none"`, or nil for a request that states none.
    ///
    /// - Throws: ``NFKMLXError/unsupportedConfiguration(_:)`` for a value ``named(_:)`` does not read.
    static func requested(in request: NFKInferenceRequest) throws -> NFKMLXToolCallFormat?? {
        guard let value = request.parameter(forKey: NFKMLXGenerationParameterKey.toolCallFormat) else { return nil }
        guard let format = named(value) else {
            let names = all.map { "\"\($0.name)\"" }.joined(separator: ", ")
            throw NFKMLXError.unsupportedConfiguration(
                "\(NFKMLXGenerationParameterKey.toolCallFormat) is one of \(names), or \"none\"; \"\(value)\" names no "
                + "format")
        }
        return .some(format)
    }

    public override func isEqual(_ object: Any?) -> Bool {
        (object as? NFKMLXToolCallFormat)?.name == name
    }

    public override var hash: Int { name.hash }

    /// The marker text the format's reader finds in a reply, which a reply keeps where the release marks
    /// a marker's token special.
    var markers: [String] {
        switch self {
        case .hermes, .qwenXML: return ["<tool_call>", "</tool_call>"]
        case .gemma: return ["<|tool_call>", "<tool_call|>", "<|\"|>"]
        case .harmony: return ["<|start|>", "<|channel|>", "<|message|>", "<|constrain|>", "<|end|>", "<|call|>", "<|return|>"]
        case .deepSeek: return ["<｜tool▁calls▁begin｜>", "<｜tool▁call▁begin｜>", "<｜tool▁sep｜>", "<｜tool▁call▁end｜>",
                                "<｜tool▁calls▁end｜>"]
        case .dsml: return ["｜DSML｜"]
        case .mistral: return ["[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"]
        case .granite: return ["<|tool_call|>"]
        case .llama: return ["<|python_tag|>"]
        case .nemotron: return ["<TOOLCALL>", "</TOOLCALL>"]
        case .phi: return ["<|tool_call|>", "<|/tool_call|>"]
        case .functionGemma: return ["<start_function_call>", "<end_function_call>", "<escape>"]
        default: return []
        }
    }

    // MARK: Reading calls

    /// One call read from a reply: the tool's name and its arguments, an `NFKJinjaOrderedObject` in
    /// the order the model wrote them. A call whose arguments do not read has empty arguments and
    /// keeps the model's text of them in `unreadArguments`.
    struct Call {
        let name: String
        let arguments: NFKJinjaOrderedObject
        var unreadArguments: String? = nil
    }

    /// The reply's text with the calls taken out, and the calls. `tools` are the declarations the
    /// request offered, whose schemas type the values of a syntax that writes them as text.
    ///
    /// @discussion A call is read whatever tool it names; the caller answers a name it did not
    /// declare. A call whose name reads and whose arguments do not is still a call, with its
    /// arguments as written. A JSON call that is not one whole value, such as one missing its closing
    /// brace, is read from its `name` and the first whole value after its `arguments` key. A span
    /// with no name to read stays in the text.
    func read(_ reply: String, tools: [[String: Any]]) -> (content: String, calls: [Call]) {
        switch self {
        case .qwenXML: return readQwenXML(reply, tools: tools)
        case .gemma: return readGemma(reply)
        case .harmony: return readHarmony(reply)
        case .deepSeek: return readDeepSeek(reply)
        case .dsml: return readDSML(reply)
        case .mistral: return readMistral(reply)
        case .granite: return readJSONList(reply, after: "<|tool_call|>")
        case .llama: return readLlama(reply)
        case .nemotron:
            return readSpans(reply, open: "<TOOLCALL>", close: "</TOOLCALL>") { body in
                let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
                return (NFKJinjaOrderedJSON.parse(trimmed) as? [Any])?.compactMap { call(fromJSON: $0) }.nilIfEmpty
                    ?? call(fromUnreadJSON: trimmed).map { [$0] }
            }
        case .phi: return readPhi(reply)
        case .functionGemma: return readFunctionGemma(reply)
        case .pythonic: return readPythonic(reply)
        default: return readHermes(reply)
        }
    }

    /// The call a JSON object names: `name` with `arguments` (or `parameters`), as an object or as
    /// the JSON text of one.
    private func call(fromJSON value: Any?) -> Call? {
        guard let object = value as? NFKJinjaOrderedObject,
              let name = object.pairs.first(where: { $0.0 == "name" })?.1 as? String else { return nil }
        let raw = object.pairs.first(where: { $0.0 == "arguments" || $0.0 == "parameters" })?.1
        if let arguments = raw as? NFKJinjaOrderedObject { return Call(name: name, arguments: arguments) }
        if let text = raw as? String, let parsed = NFKJinjaOrderedJSON.parse(text) as? NFKJinjaOrderedObject {
            return Call(name: name, arguments: parsed)
        }
        return Call(name: name, arguments: NFKJinjaOrderedObject(pairs: []))
    }

    /// The call in JSON text that is not one whole value: its `name`, written before its arguments,
    /// and the first whole value after its `arguments` (or `parameters`) key. Arguments that do not
    /// read as an object are kept as written. Nil when no name precedes the arguments.
    private func call(fromUnreadJSON text: String) -> Call? {
        guard let nameMatch = try? Regex(#""name"\s*:\s*("(?:[^"\\]|\\.)*")"#).firstMatch(in: text),
              let literal = nameMatch.output[1].substring,
              let name = NFKJinjaOrderedJSON.parse(String(literal)) as? String else { return nil }
        guard let key = try? Regex(#""(?:arguments|parameters)"\s*:"#).firstMatch(in: text) else {
            return Call(name: name, arguments: NFKJinjaOrderedObject(pairs: []))
        }
        guard nameMatch.range.lowerBound < key.range.lowerBound else { return nil }
        let written = String(text[key.range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        return Self.call(name, arguments: NFKJinjaOrderedJSON.parseLeading(written), written: written)
    }

    /// A call to `name` with `value` as its arguments: an object, or the JSON text of one. Any other
    /// value leaves the arguments empty and keeps `written`.
    private static func call(_ name: String, arguments value: Any?, written: String) -> Call {
        if let arguments = value as? NFKJinjaOrderedObject { return Call(name: name, arguments: arguments) }
        if let text = value as? String, let arguments = NFKJinjaOrderedJSON.parse(text) as? NFKJinjaOrderedObject {
            return Call(name: name, arguments: arguments)
        }
        return Call(name: name, arguments: NFKJinjaOrderedObject(pairs: []), unreadArguments: written)
    }

    /// Each `open` … `close` span, the last one allowed to run to the end of a reply cut off at its
    /// stop token. `handle` reads a span's body; a span it cannot read stays in the content.
    private func readSpans(_ reply: String, open: String, close: String,
                           _ handle: (String) -> [Call]?) -> (content: String, calls: [Call]) {
        var content = ""
        var calls: [Call] = []
        var rest = reply[...]
        while let start = rest.range(of: open) {
            content += rest[..<start.lowerBound]
            let afterOpen = rest[start.upperBound...]
            let end = afterOpen.range(of: close)
            let body = String(end.map { afterOpen[..<$0.lowerBound] } ?? afterOpen)
            if let read = handle(body) {
                calls += read
            } else {
                content += rest[start.lowerBound..<(end?.upperBound ?? rest.endIndex)]
            }
            rest = end.map { afterOpen[$0.upperBound...] } ?? ""
        }
        content += rest
        return (content.trimmingCharacters(in: .whitespacesAndNewlines), calls)
    }

    private func readHermes(_ reply: String) -> (content: String, calls: [Call]) {
        readSpans(reply, open: "<tool_call>", close: "</tool_call>") { body in
            let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
            return (call(fromJSON: NFKJinjaOrderedJSON.parse(trimmed)) ?? call(fromUnreadJSON: trimmed)).map { [$0] }
        }
    }

    private func readQwenXML(_ reply: String, tools: [[String: Any]]) -> (content: String, calls: [Call]) {
        let wrapped = readSpans(reply, open: "<tool_call>", close: "</tool_call>") { body in
            readFunctions(body, tools: tools).nilIfEmpty
        }
        guard wrapped.calls.isEmpty else { return wrapped }
        // A model that drops the wrapper still writes the function block.
        let bare = readFunctions(reply, tools: tools)
        guard !bare.isEmpty, let first = reply.range(of: "<function=") else { return wrapped }
        return (String(reply[..<first.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines), bare)
    }

    private func readFunctions(_ text: String, tools: [[String: Any]]) -> [Call] {
        var calls: [Call] = []
        var rest = text[...]
        while let open = rest.range(of: "<function=") {
            let afterName = rest[open.upperBound...]
            guard let nameEnd = afterName.range(of: ">") else { break }
            let name = String(afterName[..<nameEnd.lowerBound]).trimmingCharacters(in: .whitespaces)
            let body = afterName[nameEnd.upperBound...]
            let end = body.range(of: "</function>")
            let block = end.map { body[..<$0.lowerBound] } ?? body
            let properties = schemaProperties(of: name, in: tools)
            var pairs: [(String, Any)] = []
            var parameters = block
            while let start = parameters.range(of: "<parameter=") {
                let afterKey = parameters[start.upperBound...]
                guard let keyEnd = afterKey.range(of: ">") else { break }
                let key = String(afterKey[..<keyEnd.lowerBound]).trimmingCharacters(in: .whitespaces)
                let valueText = afterKey[keyEnd.upperBound...]
                let valueEnd = valueText.range(of: "</parameter>")
                var value = String(valueEnd.map { valueText[..<$0.lowerBound] } ?? valueText)
                if value.hasPrefix("\n") { value.removeFirst() }
                if value.hasSuffix("\n") { value.removeLast() }
                pairs.append((key, typed(value, schema: properties[key] as? [String: Any])))
                parameters = valueEnd.map { valueText[$0.upperBound...] } ?? ""
            }
            calls.append(Call(name: name, arguments: NFKJinjaOrderedObject(pairs: pairs)))
            rest = end.map { body[$0.upperBound...] } ?? ""
        }
        return calls
    }

    private func schemaProperties(of tool: String, in tools: [[String: Any]]) -> [String: Any] {
        for declaration in tools {
            let function = declaration["function"] as? [String: Any] ?? declaration
            guard function["name"] as? String == tool else { continue }
            let parameters = function["parameters"] as? [String: Any]
            return parameters?["properties"] as? [String: Any] ?? [:]
        }
        return [:]
    }

    /// A parameter written as text, read as its schema's type. A string, or a parameter the schema
    /// does not name, stays the text the model wrote.
    private func typed(_ text: String, schema: [String: Any]?) -> Any {
        guard let type = schema?["type"] as? String, type != "string" else { return text }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        switch type {
        case "integer":
            if let integer = Int(trimmed) { return NSNumber(value: integer) }
        case "number":
            if let integer = Int(trimmed) { return NSNumber(value: integer) }
            if let double = Double(trimmed) { return NSNumber(value: double) }
        case "boolean":
            if trimmed.lowercased() == "true" { return NSNumber(value: true) }
            if trimmed.lowercased() == "false" { return NSNumber(value: false) }
        default:
            if let parsed = NFKJinjaOrderedJSON.parse(trimmed) { return parsed }
        }
        return text
    }

    private func readGemma(_ reply: String) -> (content: String, calls: [Call]) {
        readSpans(reply, open: "<|tool_call>", close: "<tool_call|>") { Self.gemmaCall($0, quote: "<|\"|>") }
    }

    private func readFunctionGemma(_ reply: String) -> (content: String, calls: [Call]) {
        readSpans(reply, open: "<start_function_call>", close: "<end_function_call>") { Self.gemmaCall($0, quote: "<escape>") }
    }

    /// The call in a Gemma span body, `call:name{…}`, its strings between two `quote` markers.
    private static func gemmaCall(_ body: String, quote: String) -> [Call]? {
        guard body.hasPrefix("call:"), let brace = body.firstIndex(of: "{") else { return nil }
        let name = String(body[body.index(body.startIndex, offsetBy: 5)..<brace])
        var reader = NFKGemmaArgumentReader(String(body[brace...]), quote: quote)
        guard let arguments = reader.object() else {
            return [Call(name: name, arguments: NFKJinjaOrderedObject(pairs: []), unreadArguments: String(body[brace...]))]
        }
        return [Call(name: name, arguments: arguments)]
    }

    /// The first bracketed list of calls in the reply, `[name(key=value, …), …]`; the text before it is the
    /// content. A list that does not read as calls stays in the text.
    private func readPythonic(_ reply: String) -> (content: String, calls: [Call]) {
        let characters = Array(reply)
        var start = 0
        while let open = characters[start...].firstIndex(of: "[") {
            var reader = NFKPythonicCallReader(characters, at: open)
            if let calls = reader.calls(), !calls.isEmpty {
                let content = String(characters[..<open]) + String(characters[reader.position...])
                return (content.trimmingCharacters(in: .whitespacesAndNewlines), calls)
            }
            start = open + 1
        }
        return (reply.trimmingCharacters(in: .whitespacesAndNewlines), [])
    }

    /// gpt-oss addresses a call `to=functions.name` in a commentary message whose body, after
    /// `<|message|>`, is the arguments' JSON, ended by `<|call|>`. The final message is the content.
    private func readHarmony(_ reply: String) -> (content: String, calls: [Call]) {
        var calls: [Call] = []
        var content = reply
        var rest = reply[...]
        while let address = rest.range(of: "to=functions.") {
            let afterAddress = rest[address.upperBound...]
            let nameEnd = afterAddress.firstIndex { $0 == " " || $0 == "<" } ?? afterAddress.endIndex
            let name = String(afterAddress[..<nameEnd])
            guard let message = afterAddress.range(of: "<|message|>") else { break }
            let body = afterAddress[message.upperBound...]
            let end = body.range(of: "<|call|>") ?? body.range(of: "<|end|>")
            let argumentsText = String(end.map { body[..<$0.lowerBound] } ?? body).trimmingCharacters(in: .whitespacesAndNewlines)
            calls.append(Self.call(name, arguments: NFKJinjaOrderedJSON.parse(argumentsText), written: argumentsText))
            let spanStart = rest[..<address.lowerBound].range(of: "<|start|>", options: .backwards)?.lowerBound
                ?? rest[..<address.lowerBound].range(of: "<|channel|>", options: .backwards)?.lowerBound
                ?? address.lowerBound
            content = content.replacingOccurrences(of: String(rest[spanStart..<(end?.upperBound ?? rest.endIndex)]), with: "")
            rest = end.map { body[$0.upperBound...] } ?? ""
        }
        for marker in ["<|start|>assistant", "<|channel|>final<|message|>", "<|channel|>commentary<|message|>",
                       "<|end|>", "<|return|>", "<|call|>"] {
            content = content.replacingOccurrences(of: marker, with: "")
        }
        return (content.trimmingCharacters(in: .whitespacesAndNewlines), calls)
    }

    private func readDeepSeek(_ reply: String) -> (content: String, calls: [Call]) {
        let begin = "<｜tool▁call▁begin｜>", separator = "<｜tool▁sep｜>", end = "<｜tool▁call▁end｜>"
        let calls = readSpans(reply, open: begin, close: end) { body in
            guard let split = body.range(of: separator) else { return nil }
            var name = String(body[..<split.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            var argumentsText = String(body[split.upperBound...])
            // V3 writes `function<｜tool▁sep｜>name` and the arguments in a fenced JSON block.
            if name == "function", let newline = argumentsText.firstIndex(of: "\n") {
                name = String(argumentsText[..<newline]).trimmingCharacters(in: .whitespaces)
                argumentsText = String(argumentsText[newline...])
                    .replacingOccurrences(of: "```json", with: "").replacingOccurrences(of: "```", with: "")
            }
            let written = argumentsText.trimmingCharacters(in: .whitespacesAndNewlines)
            return [Self.call(name, arguments: NFKJinjaOrderedJSON.parse(written), written: written)]
        }.calls
        guard !calls.isEmpty else { return (reply.trimmingCharacters(in: .whitespacesAndNewlines), []) }
        let firstMarker = ["<｜tool▁calls▁begin｜>", begin].compactMap { reply.range(of: $0)?.lowerBound }.min()!
        return (String(reply[..<firstMarker]).trimmingCharacters(in: .whitespacesAndNewlines), calls)
    }

    /// The calls in a reply's DSML block. A block the token limit cut reads up to where it stops, and
    /// an `invoke` with no name to read leaves the block in the content.
    private func readDSML(_ reply: String) -> (content: String, calls: [Call]) {
        let spellings = [("<｜DSML｜ calls>", "</｜DSML｜ calls>"), ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>")]
        guard let (open, close) = spellings.first(where: { reply.contains($0.0) }) else {
            return (reply.trimmingCharacters(in: .whitespacesAndNewlines), [])
        }
        return readSpans(reply, open: open, close: close) { body in
            Self.dsmlInvocations(in: body).nilIfEmpty
        }
    }

    /// Each `invoke` element of a DSML block, its parameters in the order the model wrote them.
    private static func dsmlInvocations(in body: String) -> [Call] {
        let dsmlInvoke = try! Regex(#"<｜DSML｜ ?invoke name="(.*?)">(.*?)(?:</｜DSML｜ ?invoke>|$)"#)
            .dotMatchesNewlines()
        let dsmlParameter = try! Regex(
            #"<｜DSML｜ ?parameter name="(.*?)" string="(true|false)">(.*?)(?:</｜DSML｜ ?parameter>|$)"#)
            .dotMatchesNewlines()
        return body.matches(of: dsmlInvoke).compactMap { match -> Call? in
            guard let name = match.output[1].substring, let fields = match.output[2].substring else { return nil }
            let pairs: [(String, Any)] = fields.matches(of: dsmlParameter).compactMap { field in
                guard let key = field.output[1].substring, let kind = field.output[2].substring,
                      let value = field.output[3].substring else { return nil }
                let text = String(value)
                return (String(key), kind == "false" ? NFKJinjaOrderedJSON.parse(text) ?? text : text)
            }
            return Call(name: String(name), arguments: NFKJinjaOrderedObject(pairs: pairs))
        }
    }

    private func readMistral(_ reply: String) -> (content: String, calls: [Call]) {
        guard let first = reply.range(of: "[TOOL_CALLS]") else { return (reply.trimmingCharacters(in: .whitespacesAndNewlines), []) }
        let content = String(reply[..<first.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
        var calls: [Call] = []
        for segment in reply[first.upperBound...].components(separatedBy: "[TOOL_CALLS]") {
            let trimmed = segment.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.hasPrefix("[") {
                if let list = NFKJinjaOrderedJSON.parse(trimmed) as? [Any] {
                    calls += list.compactMap { call(fromJSON: $0) }
                } else if let call = call(fromUnreadJSON: trimmed) {
                    calls.append(call)
                }
            } else if let args = trimmed.range(of: "[ARGS]") {
                let name = String(trimmed[..<args.lowerBound])
                let written = String(trimmed[args.upperBound...])
                calls.append(Self.call(name, arguments: NFKJinjaOrderedJSON.parse(written), written: written))
            }
        }
        return (content, calls)
    }

    private func readJSONList(_ reply: String, after marker: String) -> (content: String, calls: [Call]) {
        guard let start = reply.range(of: marker) else { return (reply.trimmingCharacters(in: .whitespacesAndNewlines), []) }
        let listText = String(reply[start.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        let parsed = NFKJinjaOrderedJSON.parse(listText)
        let entries = parsed as? [Any] ?? (parsed.map { [$0] } ?? [])
        let calls = parsed == nil ? call(fromUnreadJSON: listText).map { [$0] } ?? [] : entries.compactMap { call(fromJSON: $0) }
        guard !calls.isEmpty else { return (reply.trimmingCharacters(in: .whitespacesAndNewlines), []) }
        return (String(reply[..<start.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines), calls)
    }

    private func readPhi(_ reply: String) -> (content: String, calls: [Call]) {
        let tagged = readSpans(reply, open: "<|tool_call|>", close: "<|/tool_call|>") { body in
            let trimmed = body.trimmingCharacters(in: .whitespacesAndNewlines)
            return phiCalls(NFKJinjaOrderedJSON.parse(trimmed)).nilIfEmpty ?? call(fromUnreadJSON: trimmed).map { [$0] }
        }
        guard tagged.calls.isEmpty, let marker = reply.range(of: "functools[") else { return tagged }
        let listText = String(reply[reply.index(before: marker.upperBound)...])
        let calls = phiCalls(NFKJinjaOrderedJSON.parseLeading(listText))
        guard !calls.isEmpty else { return tagged }
        return (String(reply[..<marker.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines), calls)
    }

    /// The calls a Phi-4-mini list holds, each a call object or one wrapped as `{"type": "function",
    /// "function": {…}}`. A lone object is a list of one.
    private func phiCalls(_ value: Any?) -> [Call] {
        let entries = value as? [Any] ?? value.map { [$0] } ?? []
        return entries.compactMap { entry in
            if let function = (entry as? NFKJinjaOrderedObject)?.pairs.first(where: { $0.0 == "function" })?.1
                as? NFKJinjaOrderedObject {
                return call(fromJSON: function)
            }
            return call(fromJSON: entry)
        }
    }

    private func readLlama(_ reply: String) -> (content: String, calls: [Call]) {
        let body = reply.replacingOccurrences(of: "<|python_tag|>", with: "").trimmingCharacters(in: .whitespacesAndNewlines)
        guard body.hasPrefix("{"), let call = call(fromJSON: NFKJinjaOrderedJSON.parse(body)) ?? call(fromUnreadJSON: body) else {
            return (reply.trimmingCharacters(in: .whitespacesAndNewlines), [])
        }
        return ("", [call])
    }
}

/// Gemma 4's argument syntax: bare keys, strings between `<|"|>` marks, and JSON's other values.
private struct NFKGemmaArgumentReader {
    private let text: [Character]
    private var i = 0
    private let quote: [Character]

    init(_ text: String, quote: String) {
        self.text = Array(text)
        self.quote = Array(quote)
    }

    mutating func object() -> NFKJinjaOrderedObject? {
        guard peek() == "{" else { return nil }
        i += 1
        var pairs: [(String, Any)] = []
        skipSpace()
        if peek() == "}" { i += 1; return NFKJinjaOrderedObject(pairs: pairs) }
        while i < text.count {
            skipSpace()
            let key: String
            if startsQuote() {
                guard let quoted = string() else { return nil }
                key = quoted
            } else {
                var bare = ""
                while i < text.count, text[i] != ":" { bare.append(text[i]); i += 1 }
                key = bare.trimmingCharacters(in: .whitespaces)
            }
            guard peek() == ":" else { return nil }
            i += 1
            guard let member = value() else { return nil }
            pairs.append((key, member))
            skipSpace()
            if peek() == "," { i += 1; continue }
            if peek() == "}" { i += 1; return NFKJinjaOrderedObject(pairs: pairs) }
            return nil
        }
        return nil
    }

    private mutating func value() -> Any? {
        skipSpace()
        if startsQuote() { return string() }
        switch peek() {
        case "{": return object()
        case "[":
            i += 1
            var items: [Any] = []
            skipSpace()
            if peek() == "]" { i += 1; return items }
            while i < text.count {
                guard let item = value() else { return nil }
                items.append(item)
                skipSpace()
                if peek() == "," { i += 1; continue }
                if peek() == "]" { i += 1; return items }
                return nil
            }
            return nil
        default:
            var token = ""
            while i < text.count, !",}]".contains(text[i]) { token.append(text[i]); i += 1 }
            token = token.trimmingCharacters(in: .whitespaces)
            switch token {
            case "true": return NSNumber(value: true)
            case "false": return NSNumber(value: false)
            case "null": return NSNull()
            default:
                if let integer = Int(token) { return NSNumber(value: integer) }
                if let double = Double(token) { return NSNumber(value: double) }
                return token
            }
        }
    }

    private func peek() -> Character? { i < text.count ? text[i] : nil }

    private mutating func skipSpace() {
        while i < text.count, text[i].isWhitespace { i += 1 }
    }

    private func startsQuote() -> Bool {
        i + quote.count <= text.count && Array(text[i..<i + quote.count]) == quote
    }

    private mutating func string() -> String? {
        i += quote.count
        var out = ""
        while i < text.count {
            if startsQuote() { i += quote.count; return out }
            out.append(text[i])
            i += 1
        }
        return nil
    }
}

/// Reads a Python list of keyword calls, `[name(key=value, …), …]`, from a position in a reply. A value is a
/// Python or JSON literal: a single- or double-quoted string with backslash escapes, a number, `True`, `False`,
/// `None`, their JSON spellings, a list, or a dictionary with string keys.
private struct NFKPythonicCallReader {
    private let text: [Character]
    /// Where reading stands: past the closing bracket after ``calls()`` succeeds.
    private(set) var position: Int

    init(_ text: [Character], at position: Int) {
        self.text = text
        self.position = position
    }

    /// The calls the list holds, or nil where the text at the position is not such a list.
    mutating func calls() -> [NFKMLXToolCallFormat.Call]? {
        guard peek() == "[" else { return nil }
        position += 1
        var calls: [NFKMLXToolCallFormat.Call] = []
        skipSpace()
        while position < text.count {
            guard let call = call() else { return nil }
            calls.append(call)
            skipSpace()
            if peek() == "," { position += 1; skipSpace(); continue }
            if peek() == "]" { position += 1; return calls }
            return nil
        }
        return nil
    }

    private mutating func call() -> NFKMLXToolCallFormat.Call? {
        var name = ""
        while position < text.count, text[position].isLetter || text[position].isNumber || "_.-".contains(text[position]) {
            name.append(text[position])
            position += 1
        }
        guard !name.isEmpty, let first = name.first, first.isLetter || first == "_" else { return nil }
        skipSpace()
        guard peek() == "(" else { return nil }
        position += 1
        var pairs: [(String, Any)] = []
        skipSpace()
        if peek() == ")" {
            position += 1
            return NFKMLXToolCallFormat.Call(name: name, arguments: NFKJinjaOrderedObject(pairs: pairs))
        }
        while position < text.count {
            skipSpace()
            var key = ""
            while position < text.count, text[position].isLetter || text[position].isNumber || text[position] == "_" {
                key.append(text[position])
                position += 1
            }
            skipSpace()
            guard !key.isEmpty, peek() == "=" else { return nil }
            position += 1
            guard let member = value() else { return nil }
            pairs.append((key, member))
            skipSpace()
            if peek() == "," { position += 1; continue }
            if peek() == ")" {
                position += 1
                return NFKMLXToolCallFormat.Call(name: name, arguments: NFKJinjaOrderedObject(pairs: pairs))
            }
            return nil
        }
        return nil
    }

    private mutating func value() -> Any? {
        skipSpace()
        switch peek() {
        case "\"", "'": return string()
        case "[":
            position += 1
            var items: [Any] = []
            skipSpace()
            if peek() == "]" { position += 1; return items }
            while position < text.count {
                guard let item = value() else { return nil }
                items.append(item)
                skipSpace()
                if peek() == "," { position += 1; skipSpace(); if peek() == "]" { position += 1; return items }; continue }
                if peek() == "]" { position += 1; return items }
                return nil
            }
            return nil
        case "{":
            position += 1
            var pairs: [(String, Any)] = []
            skipSpace()
            if peek() == "}" { position += 1; return NFKJinjaOrderedObject(pairs: pairs) }
            while position < text.count {
                skipSpace()
                guard let key = value() as? String else { return nil }
                skipSpace()
                guard peek() == ":" else { return nil }
                position += 1
                guard let member = value() else { return nil }
                pairs.append((key, member))
                skipSpace()
                if peek() == "," { position += 1; continue }
                if peek() == "}" { position += 1; return NFKJinjaOrderedObject(pairs: pairs) }
                return nil
            }
            return nil
        default:
            var token = ""
            while position < text.count, text[position].isLetter || text[position].isNumber || "+-._".contains(text[position]) {
                token.append(text[position])
                position += 1
            }
            switch token {
            case "True", "true": return NSNumber(value: true)
            case "False", "false": return NSNumber(value: false)
            case "None", "null": return NSNull()
            default:
                if let integer = Int(token) { return NSNumber(value: integer) }
                if let double = Double(token) { return NSNumber(value: double) }
                return nil
            }
        }
    }

    private mutating func string() -> String? {
        guard let quote = peek() else { return nil }
        position += 1
        var out = ""
        while position < text.count {
            let character = text[position]
            position += 1
            if character == quote { return out }
            if character == "\\", position < text.count {
                let escaped = text[position]
                position += 1
                switch escaped {
                case "n": out.append("\n")
                case "t": out.append("\t")
                case "r": out.append("\r")
                case "u" where position + 4 <= text.count:
                    if let scalar = UInt32(String(text[position ..< position + 4]), radix: 16).flatMap(Unicode.Scalar.init) {
                        out.unicodeScalars.append(scalar)
                        position += 4
                    }
                default: out.append(escaped)
                }
                continue
            }
            out.append(character)
        }
        return nil
    }

    private func peek() -> Character? { position < text.count ? text[position] : nil }

    private mutating func skipSpace() {
        while position < text.count, text[position].isWhitespace { position += 1 }
    }
}

private extension Array {
    var nilIfEmpty: Self? { isEmpty ? nil : self }
}

/// Tool calling for the on-device language backends.
enum NFKMLXToolCalling {

    /// The record format a backend keeps its own assistant turns in: the reasoning the turn showed.
    static let recordFormat = "mlx-chat-template"

    /// Whether a request needs the release's chat template to carry its tools: it offers tools, or
    /// its conversation holds a call or an answer.
    static func carriesTools(_ request: NFKInferenceRequest) -> Bool {
        if templateTools(for: request) != nil { return true }
        return request.messages?.contains { $0["role"] as? String == "tool" || $0["tool_calls"] != nil } ?? false
    }

    /// The template a request renders through: the one the options name, or, for a request that
    /// carries tools on a backend whose options name none, the release's own `chat_template`, since
    /// only that template writes the release's tool format.
    static func template(_ chosen: NFKMLXChatTemplate, for request: NFKInferenceRequest,
                         releaseDirectoryURL: URL?) -> NFKMLXChatTemplate {
        guard case .none = chosen, carriesTools(request),
              let template = releaseDirectoryURL.flatMap(NFKMLXLanguage.chatTemplate(inDirectory:)) else { return chosen }
        return .jinja(template: template)
    }

    /// The template a Mistral release reads tools through, written to `mistral_common`'s v7 instruct
    /// encoding: each system turn in place, the declarations in `[AVAILABLE_TOOLS]` before the last run
    /// of user turns, consecutive user turns joined by a blank line inside one `[INST]`, each call list
    /// after `[TOOL_CALLS]` as `{"name", "arguments", "id"}` objects, and each answer in `[TOOL_RESULTS]`
    /// under its call's id.
    static let mistralToolTemplate = #"""
        {%- set ns = namespace(last_user=-1) %}
        {%- for message in messages %}
            {%- if message.role == 'user' and (loop.first or messages[loop.index0 - 1].role != 'user') %}
                {%- set ns.last_user = loop.index0 %}
            {%- endif %}
        {%- endfor %}
        {{- bos_token }}
        {%- for message in messages %}
            {%- if message.role == 'system' %}
                {{- '[SYSTEM_PROMPT]' + message.content + '[/SYSTEM_PROMPT]' }}
            {%- elif message.role == 'user' %}
                {%- if loop.first or messages[loop.index0 - 1].role != 'user' %}
                    {%- if tools and loop.index0 == ns.last_user %}
                        {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}
                    {%- endif %}
                    {{- '[INST]' + message.content }}
                {%- else %}
                    {{- '\n\n' + message.content }}
                {%- endif %}
                {%- if loop.last or messages[loop.index0 + 1].role != 'user' %}
                    {{- '[/INST]' }}
                {%- endif %}
            {%- elif message.role == 'assistant' %}
                {%- if message.content %}
                    {{- message.content }}
                {%- endif %}
                {%- if message.tool_calls %}
                    {{- '[TOOL_CALLS][' }}
                    {%- for call in message.tool_calls %}
                        {%- set arguments = call.function.arguments %}
                        {{- '{"name": ' + (call.function.name | tojson) + ', "arguments": ' }}
                        {%- if arguments is string %}
                            {{- arguments }}
                        {%- else %}
                            {{- arguments | tojson }}
                        {%- endif %}
                        {{- ', "id": ' + (call.id | tojson) + '}' }}
                        {%- if not loop.last %}
                            {{- ', ' }}
                        {%- endif %}
                    {%- endfor %}
                    {{- ']' }}
                {%- endif %}
                {{- eos_token }}
            {%- elif message.role == 'tool' %}
                {{- '[TOOL_RESULTS]' + message.tool_call_id + '[TOOL_CONTENT]' + message.content + '[/TOOL_RESULTS]' }}
            {%- endif %}
        {%- endfor %}
        """#

    /// Whether a release's own template is a Mistral v7 instruct template that renders no tools while
    /// its vocabulary holds the v7 tool tokens: Mistral Small 3, whose tools `mistral_common` encodes.
    static func takesMistralToolTemplate(_ template: String, specialTokens: [String: Int]) -> Bool {
        template.contains("[SYSTEM_PROMPT]") && template.contains("[INST]")
            && NFKMLXToolCallFormat.detected(inChatTemplate: template) == nil
            && specialTokens["[AVAILABLE_TOOLS]"] != nil && specialTokens["[TOOL_RESULTS]"] != nil
    }

    /// The template a tool request renders through on a release ``takesMistralToolTemplate(_:specialTokens:)``
    /// accepts: ``mistralToolTemplate`` with the release's begin and end markers. Any other template stands.
    static func mistralToolTemplate(replacing chosen: NFKMLXChatTemplate, for request: NFKInferenceRequest,
                                    specialTokens: [String: Int]) -> NFKMLXChatTemplate {
        guard carriesTools(request), case .jinja(let template, let bosToken, let eosToken) = chosen,
              takesMistralToolTemplate(template, specialTokens: specialTokens) else { return chosen }
        return .jinja(template: mistralToolTemplate, bosToken: bosToken, eosToken: eosToken)
    }

    /// The template a Mistral release reads tools through, written to `mistral_common`'s v3 instruct
    /// encoding (Pixtral's tekken): the system turns joined by a blank line before the text of the last run
    /// of user turns, the declarations in `[AVAILABLE_TOOLS]` before that run, consecutive user turns in one
    /// `[INST]` with a blank line between adjacent texts, an empty user turn first where the conversation
    /// opens on another role, each call list after `[TOOL_CALLS]` as `{"name", "arguments", "id"}` objects,
    /// and each answer in `[TOOL_RESULTS]` as `{"content", "call_id"}` with its content read as JSON where it
    /// is JSON. An image part writes `[IMG]`, which the vision prompt replaces with the image's expansion.
    static let mistralV3ToolTemplate = #"""
        {%- set ns = namespace(system='', last_user=-1, opens_on_user=false, seen=false, text=false, calls=0) %}
        {%- for message in messages %}
            {%- if message.role == 'system' %}
                {%- if message.content %}
                    {%- if ns.system %}
                        {%- set ns.system = ns.system + '\n\n' %}
                    {%- endif %}
                    {%- set ns.system = ns.system + message.content %}
                {%- endif %}
            {%- else %}
                {%- if not ns.seen %}
                    {%- set ns.opens_on_user = message.role == 'user' %}
                    {%- set ns.seen = true %}
                {%- endif %}
                {%- if message.role == 'user' and (loop.first or messages[loop.index0 - 1].role != 'user') %}
                    {%- set ns.last_user = loop.index0 %}
                {%- endif %}
            {%- endif %}
        {%- endfor %}
        {{- bos_token }}
        {%- if not ns.opens_on_user %}
            {%- if tools and ns.last_user == -1 %}
                {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}
            {%- endif %}
            {{- '[INST]' }}
            {%- if ns.last_user == -1 and ns.system %}
                {{- ns.system + '\n\n' }}
            {%- endif %}
            {{- '[/INST]' }}
        {%- endif %}
        {%- for message in messages %}
            {%- set opens = loop.first or messages[loop.index0 - 1].role != message.role %}
            {%- set closes = loop.last or messages[loop.index0 + 1].role != message.role %}
            {%- if message.role == 'user' %}
                {%- if opens %}
                    {%- if tools and loop.index0 == ns.last_user %}
                        {{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}
                    {%- endif %}
                    {{- '[INST]' }}
                    {%- if loop.index0 == ns.last_user and ns.system %}
                        {{- ns.system + '\n\n' }}
                    {%- endif %}
                    {%- set ns.text = false %}
                {%- endif %}
                {%- if message.content is string %}
                    {%- if message.content %}
                        {%- if ns.text %}
                            {{- '\n\n' }}
                        {%- endif %}
                        {{- message.content }}
                        {%- set ns.text = true %}
                    {%- endif %}
                {%- else %}
                    {%- for part in message.content %}
                        {%- if part.type == 'image' %}
                            {{- '[IMG]' }}
                            {%- set ns.text = false %}
                        {%- elif part.text %}
                            {%- if ns.text %}
                                {{- '\n\n' }}
                            {%- endif %}
                            {{- part.text }}
                            {%- set ns.text = true %}
                        {%- endif %}
                    {%- endfor %}
                {%- endif %}
                {%- if closes %}
                    {{- '[/INST]' }}
                {%- endif %}
            {%- elif message.role == 'assistant' %}
                {%- if opens %}
                    {%- set ns.text = false %}
                    {%- set ns.calls = 0 %}
                {%- endif %}
                {%- if message.content %}
                    {%- if ns.text %}
                        {{- '\n\n' }}
                    {%- endif %}
                    {%- if closes %}
                        {{- message.content.rstrip(' ') }}
                    {%- else %}
                        {{- message.content }}
                    {%- endif %}
                    {%- set ns.text = true %}
                {%- endif %}
                {%- for call in message.tool_calls or [] %}
                    {%- if ns.calls == 0 %}
                        {{- '[TOOL_CALLS][' }}
                    {%- else %}
                        {{- ', ' }}
                    {%- endif %}
                    {%- set arguments = call.function.arguments %}
                    {{- '{"name": ' + (call.function.name | tojson) + ', "arguments": ' }}
                    {%- if arguments is string and not arguments %}
                        {{- '{}' }}
                    {%- else %}
                        {{- arguments | tojson }}
                    {%- endif %}
                    {%- if call.id and call.id != 'null' %}
                        {{- ', "id": ' + (call.id | tojson) }}
                    {%- endif %}
                    {{- '}' }}
                    {%- set ns.calls = ns.calls + 1 %}
                {%- endfor %}
                {%- if closes %}
                    {%- if ns.calls > 0 %}
                        {{- ']' }}
                    {%- endif %}
                    {{- eos_token }}
                {%- endif %}
            {%- elif message.role == 'tool' %}
                {{- '[TOOL_RESULTS]{"content": ' + (message.mistral_content | tojson) + ', "call_id": '
                    + (message.tool_call_id | tojson) + '}[/TOOL_RESULTS]' }}
            {%- endif %}
        {%- endfor %}
        """#

    /// Whether a release's own template is a Mistral instruct template before v7 (`[INST]` without
    /// `[SYSTEM_PROMPT]`) that renders no tools while its vocabulary holds the tool tokens: Pixtral 12B, whose
    /// tools `mistral_common` encodes in its v3 form.
    static func takesMistralV3ToolTemplate(_ template: String, specialTokens: [String: Int]) -> Bool {
        template.contains("[INST]") && !template.contains("[SYSTEM_PROMPT]")
            && NFKMLXToolCallFormat.detected(inChatTemplate: template) == nil
            && ["[AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[TOOL_RESULTS]"].allSatisfy { specialTokens[$0] != nil }
    }

    /// The id a Mistral release reads for a call: nine letters and digits, the last nine of the id's own,
    /// padded with leading zeros where it has fewer. A call and its answer map to the same id.
    static func mistralCallIdentifier(_ identifier: String) -> String {
        let alphanumerics = identifier.unicodeScalars.filter { $0.isASCII && CharacterSet.alphanumerics.contains($0) }
        let tail = String(String.UnicodeScalarView(alphanumerics.suffix(9)))
        return String(repeating: "0", count: max(0, 9 - tail.count)) + tail
    }

    /// The format a request names, or the one `template` shows.
    static func format(for request: NFKInferenceRequest, template: String?) throws -> NFKMLXToolCallFormat? {
        if let named = try NFKMLXToolCallFormat.requested(in: request) {
            return named
        }
        return template.flatMap(NFKMLXToolCallFormat.detected(inChatTemplate:))
    }

    /// The prompt a tool request renders on a backend that builds its plain chats without the
    /// release's template: that template over the prepared conversation and the tools, with the
    /// syntax it shows. Nil when the request carries no tools or the release ships no template, so the
    /// backend's own prompt stands. `variables` are further bindings the template reads.
    static func toolPrompt(for request: NFKInferenceRequest, template: String?, source: String,
                           bosToken: String = "", eosToken: String = "",
                           variables: [String: Any] = [:]) throws -> (text: String, format: NFKMLXToolCallFormat?)? {
        guard carriesTools(request), let template,
              let messages = try NFKMLXMessageContent.messages(of: request) else { return nil }
        let format = try format(for: request, template: template)
        let text = try NFKMLXChatTemplateRenderer.render(template, messages: templateMessages(messages, format: format, source: source),
                                                         bosToken: bosToken, eosToken: eosToken,
                                                         tools: templateTools(for: request), variables: variables)
        return (text, format)
    }

    /// The stops a tool request generates to: the release's generation-config ids and its
    /// end-of-sequence id. A tool call ends the turn at a marker of its own (gpt-oss's `<|call|>`),
    /// which only the generation config names. Nil leaves the backend's own stop.
    static func toolStops(for request: NFKInferenceRequest, chosen: Set<Int>, endOfSequence: Int,
                          releaseDirectoryURL: URL?) -> Set<Int>? {
        guard chosen.isEmpty, carriesTools(request) else { return nil }
        var stops = generationConfigStops(directoryURL: releaseDirectoryURL)
        guard !stops.isEmpty else { return nil }
        if endOfSequence >= 0 { stops.insert(endOfSequence) }
        return stops
    }

    /// The ids a release's `generation_config.json` lists as ending generation. An instruct release
    /// ends a turn on its own marker, which only the generation config names.
    static func generationConfigStops(directoryURL: URL?) -> Set<Int> {
        guard let url = directoryURL?.appendingPathComponent("generation_config.json"),
              let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [] }
        if let single = json["eos_token_id"] as? NSNumber { return [single.intValue] }
        return Set((json["eos_token_id"] as? [NSNumber] ?? []).map(\.intValue))
    }

    /// The declarations a request offers, in the wire shape chat templates render: each
    /// `{"type": "function", "function": {name, description, parameters}}`.
    static func templateTools(for request: NFKInferenceRequest) -> [[String: Any]]? {
        guard let declared = request.parameter(forKey: NFKParameterTools) as? [[String: Any]], !declared.isEmpty else {
            return nil
        }
        return declared.map { $0["type"] != nil ? $0 : ["type": "function", "function": $0] }
    }

    /// A conversation in the shape chat templates read. Each call's arguments become an object in
    /// the order the model wrote them; each answer carries its tool's name and states a failure in
    /// its text; an assistant turn this backend wrote gets its reasoning back under
    /// `reasoning_content` and, without content, `thinking`, which gpt-oss reads. harmony renders
    /// one call per assistant message, so a turn with several becomes one message per call, each
    /// followed by its answer. The ``NFKMLXToolCallFormat/mistral`` format takes each id through
    /// ``mistralCallIdentifier(_:)`` and gives each answer its content as JSON under `mistral_content`,
    /// which ``mistralV3ToolTemplate`` writes.
    static func templateMessages(_ messages: [[String: Any]], format: NFKMLXToolCallFormat?,
                                 source: String) -> [[String: Any]] {
        let prepared = preparedMessages(messages, format: format, source: source)
        return format == .mistral ? prepared.map(withMistralIdentifiers) : prepared
    }

    private static func withMistralIdentifiers(_ message: [String: Any]) -> [String: Any] {
        var mapped = message
        if let identifier = message["tool_call_id"] as? String {
            mapped["tool_call_id"] = mistralCallIdentifier(identifier)
        }
        if message["role"] as? String == "tool" {
            // The v3 template writes the answer as `mistral_common` does: an empty answer as `{}`, and one
            // that is JSON as that value.
            let content = message["content"] as? String ?? ""
            mapped["mistral_content"] = NFKJinjaOrderedJSON.parse(content.isEmpty ? "{}" : content) ?? content
        }
        if let calls = message["tool_calls"] as? [[String: Any]] {
            mapped["tool_calls"] = calls.map { call in
                var renamed = call
                renamed["id"] = mistralCallIdentifier(call["id"] as? String ?? "")
                return renamed
            }
        }
        return mapped
    }

    private static func preparedMessages(_ messages: [[String: Any]], format: NFKMLXToolCallFormat?,
                                         source: String) -> [[String: Any]] {
        var prepared: [[String: Any]] = []
        var placed = Set<String>()
        for (index, message) in messages.enumerated() {
            switch message["role"] as? String {
            case "tool":
                let identifier = message["tool_call_id"] as? String ?? ""
                if !placed.contains(identifier) {
                    prepared.append(answer(message, in: messages, format: format))
                }
            case "assistant":
                let turns = assistantMessages(message, format: format, source: source)
                guard turns.count > 1 else {
                    prepared += turns
                    continue
                }
                let answers = messages[(index + 1)...].prefix { $0["role"] as? String == "tool" }
                for turn in turns {
                    prepared.append(turn)
                    let identifier = ((turn["tool_calls"] as? [[String: Any]])?.first?["id"] as? String) ?? ""
                    if let reply = answers.first(where: { $0["tool_call_id"] as? String == identifier }) {
                        prepared.append(answer(reply, in: messages, format: format))
                        placed.insert(identifier)
                    }
                }
            default:
                prepared.append(NFKToolMessages.messagesWithoutMetadata([message]).first ?? message)
            }
        }
        return prepared
    }

    private static func answer(_ message: [String: Any], in conversation: [[String: Any]],
                               format: NFKMLXToolCallFormat?) -> [String: Any] {
        let prefix = NFKToolMessages.isErrorToolMessage(message) ? "Error: " : ""
        var answer: [String: Any] = ["role": "tool", "tool_call_id": message["tool_call_id"] ?? "",
                                     "content": prefix + NFKToolMessages.text(ofToolMessage: message)]
        answer["name"] = NFKToolMessages.toolName(ofMessage: message, inConversation: conversation)
        // A DSML template joins a result's blocks with a blank line, which a flattened string cannot carry.
        if format == .dsml, let blocks = textBlocks(ofToolMessage: message, prefix: prefix) {
            answer["content"] = blocks
        }
        return answer
    }

    /// A tool result's text parts as `{"type": "text", "text": …}` blocks, the error prefix on the first, or
    /// nil when its content is not a part list.
    private static func textBlocks(ofToolMessage message: [String: Any], prefix: String) -> [[String: Any]]? {
        guard let parts = message["content"] as? [[String: Any]] else { return nil }
        let texts = parts.compactMap { $0["text"] as? String }
        guard !texts.isEmpty else { return nil }
        return texts.enumerated().map { index, text in
            ["type": "text", "text": index == 0 ? prefix + text : text]
        }
    }

    private static func assistantMessages(_ message: [String: Any], format: NFKMLXToolCallFormat?,
                                          source: String) -> [[String: Any]] {
        var turn = NFKToolMessages.messagesWithoutMetadata([message]).first ?? message
        let record = NFKToolMessages.record(ofMessage: message, format: recordFormat, source: source) as? [String: Any]
        let content = turn["content"] as? String ?? ""
        if let reasoning = record?["reasoning"] as? String, !reasoning.isEmpty {
            turn["reasoning_content"] = reasoning
            if content.isEmpty { turn["thinking"] = reasoning }
        }
        let calls = NFKToolMessages.toolCalls(ofAssistantMessage: message)
        guard !calls.isEmpty else { return [turn] }
        let wireCalls: [[String: Any]] = calls.map { call in
            let text = call["argumentsJSON"] as? String ?? "{}"
            let arguments: Any = NFKJinjaOrderedJSON.parse(text) as? NFKJinjaOrderedObject ?? call["arguments"] ?? [:]
            return ["id": call["id"] ?? "", "type": "function", "function": ["name": call["name"] ?? "", "arguments": arguments]]
        }
        guard format == .harmony, wireCalls.count > 1 else {
            turn["tool_calls"] = wireCalls
            return [turn]
        }
        return wireCalls.enumerated().map { index, call in
            var single = index == 0 ? turn : ["role": "assistant", "content": ""]
            single["tool_calls"] = [call]
            return single
        }
    }

    /// The markers of `format` where `request` offers tools, at which a reply's text ends and its calls begin;
    /// none for a request that offers none, whose reply is text throughout.
    static func callMarkers(for request: NFKInferenceRequest, format: NFKMLXToolCallFormat?) -> [String] {
        templateTools(for: request) != nil ? format?.markers ?? [] : []
    }

    /// The result keys ``outputs(answer:reasoning:request:format:source:)`` can write.
    static let outputKeys: Set<String> = [NFKOutputText, NFKOutputToolCalls, NFKOutputAssistantMessage]

    /// The outputs a reply becomes: its content under `NFKOutputText`, its calls under
    /// `NFKOutputToolCalls` when the request offered tools, and the turn to append next under
    /// `NFKOutputAssistantMessage`, which keeps the reasoning for this backend to render back.
    static func outputs(answer: String, reasoning: String, request: NFKInferenceRequest,
                        format: NFKMLXToolCallFormat?, source: String) -> [String: Any] {
        var content = answer
        var calls: [[String: Any]] = []
        if let tools = templateTools(for: request), let format {
            let read = format.read(answer, tools: tools)
            if !read.calls.isEmpty {
                content = read.content
                calls = read.calls.map { call in
                    let arguments = NFKMLXChatTemplateRenderer.value(from: call.arguments)
                    let identifier = "call_" + String(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24))
                    return ["id": identifier,
                            "name": call.name,
                            "arguments": foundation(call.arguments),
                            "argumentsJSON": call.unreadArguments ?? NFKJinjaJSON.encode(arguments)]
                }
            }
        }
        var outputs: [String: Any] = [NFKOutputText: content]
        if !calls.isEmpty {
            outputs[NFKOutputToolCalls] = calls
        }
        outputs[NFKOutputAssistantMessage] = NFKToolMessages.assistantMessage(
            withText: content, toolCalls: calls.isEmpty ? nil : calls,
            record: reasoning.isEmpty ? nil : ["reasoning": reasoning],
            format: reasoning.isEmpty ? nil : recordFormat, source: source)
        return outputs
    }

    /// A value read by `NFKJinjaOrderedJSON` as Foundation objects.
    static func foundation(_ value: Any) -> Any {
        switch value {
        case let object as NFKJinjaOrderedObject:
            var dictionary: [String: Any] = [:]
            for (key, member) in object.pairs { dictionary[key] = foundation(member) }
            return dictionary
        case let array as [Any]: return array.map(foundation)
        default: return value
        }
    }
}
