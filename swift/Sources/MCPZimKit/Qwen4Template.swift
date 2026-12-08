// SPDX-License-Identifier: MIT
//
// `ModelTemplate` for Qwen4 (`qwen4_moe`, e.g. Qwen4-35B-A3B), rendered
// byte-for-byte like the checkpoint's own `chat_template.jinja` with
// thinking off. Qwen4 is NOT Qwen 3.x ChatML with JSON calls:
//
//   <|im_start|>system
//   Reasoning effort is set to off.\n\n# Tools … </tools> … format …<|im_end|>
//   <|im_start|>system
//   <app preamble><|im_end|>
//   <|im_start|>user
//   …<|im_end|>
//   <|im_start|>assistant
//   <think></think>answer<tool_call>
//   <function=NAME>
//   <parameter=KEY>
//   VALUE
//   </parameter>
//   </function>
//   </tool_call><|im_end|>
//   <|im_start|>tool
//   {result}
//   <|im_end|>
//   <|im_start|>assistant
//   <think></think>
//
// The effort line is always the FIRST system turn (it carries the tools);
// a caller's system prompt is a second one. Tool calls are XML with one
// `<parameter>` per argument, string values raw, everything else JSON.
// Results come back on a real `tool` role, never wrapped as user text.

import Foundation

public struct Qwen4Template: ModelTemplate {

    public init() {}

    public var bos: String { "" }

    public var stopMarkers: [String] { ["<|im_end|>", "<|endoftext|>"] }

    public var logCategory: String { "Qwen4" }

    /// The generation prompt with thinking off; also the prefix every
    /// rendered assistant history turn carries, so a transcript only appends.
    static let assistantOpen = "<|im_start|>assistant\n<think></think>"

    public func formatSystemTurn(
        systemMessage: String, tools: [ModelToolDeclaration]
    ) -> String {
        var out = "<|im_start|>system\nReasoning effort is set to off."
        if !tools.isEmpty {
            out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            out += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            for t in tools { out += Self.toolJSON(t) + "\n" }
            out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            out += "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            out += "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
        }
        out += "<|im_end|>\n"
        if !systemMessage.isEmpty {
            out += "<|im_start|>system\n\(systemMessage)<|im_end|>\n"
        }
        return out
    }

    public func renderTranscript(
        systemPreamble: String,
        tools: [ModelToolDeclaration],
        turns: [ChatTurn]
    ) -> String {
        var out = formatSystemTurn(systemMessage: systemPreamble, tools: tools)
        for t in turns {
            switch t.role {
            case .system, .user:
                out += "<|im_start|>\(t.role.rawValue)\n\(t.text)<|im_end|>\n"
            case .assistant:
                let body = t.text.trimmingCharacters(in: .whitespacesAndNewlines)
                out += Self.assistantOpen + body + "<|im_end|>\n"
            case .tool:
                out += "<|im_start|>tool\n\(t.text)\n<|im_end|>\n"
            }
        }
        out += Self.assistantOpen
        return out
    }

    public func firstToolCall(in buffer: String) -> ToolCallMatch? {
        firstToolCall(in: buffer, allowImplicitClose: false)
    }

    public func firstToolCallAfterClip(in buffer: String) -> ToolCallMatch? {
        firstToolCall(in: buffer, allowImplicitClose: true)
    }

    /// `allowImplicitClose` is only for a finished generation: a stream
    /// still writing the call must not fire on a half-written parameter.
    public func firstToolCall(
        in buffer: String, allowImplicitClose: Bool
    ) -> ToolCallMatch? {
        guard let open = buffer.range(of: "<tool_call>") else { return nil }
        let tail = open.upperBound..<buffer.endIndex
        let bodyEnd: String.Index
        let callEnd: String.Index
        if let close = buffer.range(of: "</tool_call>", range: tail) {
            bodyEnd = close.lowerBound
            callEnd = close.upperBound
        } else if allowImplicitClose {
            if let partial = buffer.range(of: "</tool", range: tail) {
                // Keep the partial closer inside the call so history replays what the model wrote.
                bodyEnd = partial.lowerBound
                callEnd = buffer.range(of: ">", range: partial.upperBound..<buffer.endIndex)?.upperBound
                    ?? buffer.endIndex
            } else {
                bodyEnd = buffer.range(of: "<|im_end|>", range: tail)?.lowerBound ?? buffer.endIndex
                callEnd = bodyEnd
            }
        } else {
            return nil
        }
        let body = String(buffer[open.upperBound..<bodyEnd])
        guard let parsed = Self.parseFunction(body) else { return nil }
        return ToolCallMatch(range: open.lowerBound..<callEnd, name: parsed.0, arguments: parsed.1)
    }

    /// Parse `<function=NAME> (<parameter=K>\nV\n</parameter>)* </function>`.
    static func parseFunction(_ body: String) -> (String, [String: Any])? {
        guard let fn = body.range(of: "<function="),
              let nameEnd = body.range(of: ">", range: fn.upperBound..<body.endIndex)
        else { return nil }
        let name = body[fn.upperBound..<nameEnd.lowerBound]
            .trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty, !name.contains("<"), !name.contains("\n") else { return nil }
        let rest = body[nameEnd.upperBound...]
        let fnBody = rest.range(of: "</function>").map { rest[..<$0.lowerBound] } ?? rest

        var args: [String: Any] = [:]
        var cursor = fnBody.startIndex
        while let p = fnBody.range(of: "<parameter=", range: cursor..<fnBody.endIndex),
              let keyEnd = fnBody.range(of: ">", range: p.upperBound..<fnBody.endIndex)
        {
            let key = String(fnBody[p.upperBound..<keyEnd.lowerBound])
                .trimmingCharacters(in: .whitespaces)
            let valueStart = keyEnd.upperBound
            let next = fnBody.range(of: "<parameter=", range: valueStart..<fnBody.endIndex)?.lowerBound
                ?? fnBody.endIndex
            // The LAST close before the next parameter: a value may spell the tag itself.
            let close = fnBody.range(of: "</parameter>", options: .backwards, range: valueStart..<next)
            var raw = String(fnBody[valueStart..<(close?.lowerBound ?? next)])
            // The template frames a value with exactly one newline per side.
            if raw.hasPrefix("\n") { raw.removeFirst() }
            if raw.hasSuffix("\n") { raw.removeLast() }
            if !key.isEmpty { args[key] = Self.decodeValue(raw) }
            cursor = close?.upperBound ?? next
        }
        return (name, args)
    }

    /// The reference parser tries `json.loads` per value and keeps the text otherwise.
    static func decodeValue(_ raw: String) -> Any {
        guard let data = raw.data(using: .utf8),
              let v = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])
        else { return raw }
        return v
    }

    public func formatToolCall(name: String, arguments: [String: Any]) -> String {
        var out = "<tool_call>\n<function=\(name)>\n"
        for key in arguments.keys.sorted() {
            let value = arguments[key]!
            out += "<parameter=\(key)>\n"
            out += (value as? String) ?? Self.json(value)
            out += "\n</parameter>\n"
        }
        return out + "</function>\n</tool_call>"
    }

    public func formatToolResponse(name: String, payload: [String: Any]) -> String {
        // Rendered by `renderTranscript` on the native `tool` role.
        Self.json(payload)
    }

    /// Same contract as Qwen 3.x: the generation prompt opens `<think>`, so a
    /// completion may carry only `…</think>answer`.
    public func stripReasoning(_ text: String) -> String {
        QwenChatMLTemplate().stripReasoning(text)
    }

    // MARK: - JSON as the template's `tojson` writes it (", " and ": ", key order kept)

    static func toolJSON(_ t: ModelToolDeclaration) -> String {
        var props: [(String, String)] = []
        for p in t.parameters {
            var fields: [(String, String)] = [
                ("type", json(p.type.schemaName)),
                ("description", json(p.description ?? "")),
            ]
            if let ev = p.enumValues, !ev.isEmpty { fields.append(("enum", json(ev))) }
            if p.type == .array { fields.append(("items", object([("type", json("string"))]))) }
            if p.nullable { fields.append(("nullable", "true")) }
            props.append((p.name, object(fields)))
        }
        let required = t.parameters.filter(\.required).map(\.name)
        let parameters = object([
            ("type", json("object")),
            ("properties", object(props)),
            ("required", json(required)),
        ])
        let function = object([
            ("name", json(t.name)),
            ("description", json(t.description)),
            ("parameters", parameters),
        ])
        return object([("type", json("function")), ("function", function)])
    }

    static func object(_ fields: [(String, String)]) -> String {
        "{" + fields.map { json($0.0) + ": " + $0.1 }.joined(separator: ", ") + "}"
    }

    /// JSON for a Foundation value; dictionaries sort their keys so output is stable.
    static func json(_ value: Any) -> String {
        switch value {
        case let s as String:
            return quote(s)
        case let n as NSNumber:
            // objCType works on every Foundation (CFBoolean does not on Linux):
            // "c" is a JSON or Swift Bool, "d"/"f" a float; integers are never "c" from JSON.
            switch String(cString: n.objCType) {
            case "c":
                return n.boolValue ? "true" : "false"
            case "d", "f":
                let d = n.doubleValue
                return d == d.rounded() && abs(d) < 1e15 ? String(format: "%.1f", d) : "\(d)"
            default:
                return n.stringValue
            }
        case let a as [Any]:
            return "[" + a.map(json).joined(separator: ", ") + "]"
        case let d as [String: Any]:
            return object(d.keys.sorted().map { ($0, json(d[$0]!)) })
        case is NSNull:
            return "null"
        default:
            return quote(String(describing: value))
        }
    }

    static func quote(_ s: String) -> String {
        var out = "\""
        for u in s.unicodeScalars {
            switch u {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if u.value < 0x20 {
                    out += String(format: "\\u%04x", u.value)
                } else {
                    out.unicodeScalars.append(u)
                }
            }
        }
        return out + "\""
    }
}

private extension ModelToolDeclaration.Parameter.ParamType {
    var schemaName: String { rawValue.lowercased() }
}
