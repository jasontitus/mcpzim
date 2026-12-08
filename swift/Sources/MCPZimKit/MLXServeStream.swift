// SPDX-License-Identifier: MIT
//
// Wire half of the mlx-serve engine: the `/v1/completions` request body and
// the SSE stream it answers with. Pure, so the provider's only untested part
// is the URLSession plumbing. The prompt goes over already rendered by the
// host's `ModelTemplate`, exactly as the in-process engines receive it, so an
// engine A/B compares engines and never two different prompts.

import Foundation

public struct MLXServeRequest: Sendable, Equatable {
    public var model: String
    public var prompt: String
    public var maxTokens: Int
    public var temperature: Double
    public var topP: Double
    public var topK: Int
    public var presencePenalty: Double
    public var stop: [String]

    public init(
        model: String, prompt: String, maxTokens: Int, temperature: Double,
        topP: Double, topK: Int, presencePenalty: Double = 0, stop: [String] = []
    ) {
        self.model = model
        self.prompt = prompt
        self.maxTokens = maxTokens
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.presencePenalty = presencePenalty
        self.stop = stop
    }

    public func body() -> Data {
        var obj: [String: Any] = [
            "model": model,
            "prompt": prompt,
            "max_tokens": maxTokens,
            "temperature": temperature,
            "top_p": topP,
            "top_k": topK,
            "stream": true,
            "stream_options": ["include_usage": true],
        ]
        if presencePenalty != 0 { obj["presence_penalty"] = presencePenalty }
        if !stop.isEmpty { obj["stop"] = stop }
        return (try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])) ?? Data()
    }
}

/// What the server said about one generation: its own counts and clocks.
public struct MLXServeSummary: Sendable, Equatable {
    public var promptTokens = 0
    public var cachedTokens = 0
    public var completionTokens = 0
    /// Server prefill wall time; nil when the server sent no `timings`.
    public var prefillMs: Double?
    public var decodeMs: Double?
    public var decodeTokensPerSecond: Double?
    public var finishReason = "unknown"
    public init() {}
}

public enum MLXServeEvent: Equatable {
    case text(String)
    case done
}

/// Feed it SSE lines in order; it yields text and folds the rest into `summary`.
public struct MLXServeSSEParser {
    public private(set) var summary = MLXServeSummary()

    public init() {}

    public enum ParseError: Error, Equatable {
        case server(String)
    }

    public mutating func feed(line: String) throws -> MLXServeEvent? {
        guard line.hasPrefix("data:") else { return nil }  // comments, keepalives, blank lines
        let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
        if payload == "[DONE]" { return .done }
        guard let data = payload.data(using: .utf8),
              let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return nil }
        if let err = obj["error"] {
            let message = (err as? [String: Any])?["message"] as? String ?? String(describing: err)
            throw ParseError.server(message)
        }
        if let usage = obj["usage"] as? [String: Any] {
            summary.promptTokens = Self.int(usage["prompt_tokens"]) ?? summary.promptTokens
            summary.completionTokens = Self.int(usage["completion_tokens"]) ?? summary.completionTokens
            if let details = usage["prompt_tokens_details"] as? [String: Any],
               let cached = Self.int(details["cached_tokens"]) {
                summary.cachedTokens = cached
            }
        }
        if let t = obj["timings"] as? [String: Any] {
            summary.prefillMs = Self.double(t["prompt_ms"])
            summary.decodeMs = Self.double(t["predicted_ms"])
            summary.decodeTokensPerSecond = Self.double(t["predicted_per_second"])
            if let n = Self.int(t["cached_n"]) { summary.cachedTokens = n }
            if let n = Self.int(t["prompt_n"]) { summary.promptTokens = n }
            if let n = Self.int(t["predicted_n"]) { summary.completionTokens = n }
        }
        var text = ""
        for choice in obj["choices"] as? [[String: Any]] ?? [] {
            if let s = choice["text"] as? String { text += s }
            if let r = choice["finish_reason"] as? String { summary.finishReason = r }
        }
        return text.isEmpty ? nil : .text(text)
    }

    private static func int(_ v: Any?) -> Int? { (v as? NSNumber)?.intValue }
    private static func double(_ v: Any?) -> Double? { (v as? NSNumber)?.doubleValue }
}
