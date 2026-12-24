//
//  NFKMLXMessageContent.swift
//  InferKitMLX
//
//  A conversation's message content as text. A message states its content as a string or as an OpenAI-style
//  list of parts, and a language model's prompt is built from strings.
//

import Foundation
import InferKit

enum NFKMLXMessageContent {

    /// The request's messages with their content as text, or nil for a request that carries none.
    ///
    /// - Throws: ``flattened(_:)``'s error.
    static func messages(of request: NFKInferenceRequest) throws -> [[String: Any]]? {
        try request.messages.map(flattened)
    }

    /// `messages` with each list of text parts joined by newlines in the order written, which is how the
    /// server's chat route joins them. A tool answer keeps its list, since
    /// ``NFKMLXToolCalling/templateMessages(_:format:source:)`` reads its blocks. A message without content,
    /// such as an assistant turn that only calls tools, stays as it is.
    ///
    /// - Throws: ``NFKMLXError/unsupportedConfiguration(_:)`` for a part that is not text, or for content that
    ///   is neither a string nor a list of parts.
    static func flattened(_ messages: [[String: Any]]) throws -> [[String: Any]] {
        try messages.enumerated().map { index, message in
            guard let content = message["content"], !(content is String), !(content is NSNull) else { return message }
            guard let parts = content as? [Any] else {
                throw NFKMLXError.unsupportedConfiguration(
                    "the content of message \(index) is neither a string nor a list of parts")
            }
            let texts = try parts.map { try text(of: $0, message: index) }
            guard message["role"] as? String != "tool" else { return message }
            var joined = message
            joined["content"] = texts.joined(separator: "\n")
            return joined
        }
    }

    private static func text(of part: Any, message index: Int) throws -> String {
        let fields = part as? [String: Any]
        let type = fields?["type"] as? String ?? "text"
        guard type == "text", let text = fields?["text"] as? String else {
            throw NFKMLXError.unsupportedConfiguration(
                "message \(index) holds a content part of type \"\(type)\" that is not text; a message's parts are "
                + "{\"type\": \"text\", \"text\": …}, and media go under the request's own input keys, such as "
                + "\(NFKInputImage)")
        }
        return text
    }
}
