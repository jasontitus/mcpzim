// SPDX-License-Identifier: MIT

import Foundation
import MCPZimKit

public struct ToolRoundTripEntry: Equatable, Sendable {
    public let assistantEmission: String
    public let toolResponseTurn: String
    public init(assistantEmission: String, toolResponseTurn: String) {
        self.assistantEmission = assistantEmission
        self.toolResponseTurn = toolResponseTurn
    }
}

public struct ChatMessage: Identifiable, Equatable, Sendable {
    public enum Role: String, Sendable, Equatable {
        case user, assistant, tool, system
    }

    public let id: UUID
    public let role: Role
    public var text: String
    /// Per-turn context supplied to the model but not rendered in the chat
    /// bubble. Location used to live at the end of the large system message,
    /// making that otherwise-static prompt change whenever GPS drifted. Keep
    /// the exact context captured for each generic-model turn here so future
    /// transcript rebuilds remain byte-identical and llama.cpp can reuse its
    /// append-only cache.
    public var modelContext: String?
    /// When the assistant's turn contained tool calls, we stash a compact
    /// summary here so the UI can render a collapsible "Tools used" chip.
    public var toolCalls: [ToolCallTrace]
    /// Set on the assistant placeholder when the user's question was
    /// submitted; the UI renders `finishedAt − startedAt` as a
    /// friendly "⌛ 4.2 s" subtitle under the reply bubble.
    public var startedAt: Date?
    /// Set when the whole generation + tool loop + final streaming
    /// completes.
    public var finishedAt: Date?
    /// For assistant messages that involved one or more tool calls,
    /// this carries the **exact** intermediate round-trip text so a
    /// follow-up turn can rebuild the full prompt byte-for-byte and
    /// the KV cache's LCP match survives. Each entry captures:
    ///   • `assistantEmission` — the `<|tool_call>call:X{...}<tool_call|>`
    ///     text the sampler emitted (plus any trailing chars the
    ///     final sampler token decoded to).
    ///   • `toolResponseTurn` — the formatted `<|tool_response>…<|tool_response|>`
    ///     body the ChatSession fed back to the model.
    /// Empty for pure-reply assistant turns and for non-assistant roles.
    public var toolRoundTrips: [ToolRoundTripEntry] = []
    /// Vetted "where to go next" drift threads the assistant offered on this
    /// turn. The UI renders them as tappable chips on the latest assistant
    /// message; a tap dispatches the pick exactly as typing/saying it would
    /// (see `ChatSession.selectSuggestion`). Empty when nothing was offered.
    public var suggestions: [DiscoveryThread] = []
    /// User-visible provenance for grounded prose. Tool traces are a debug
    /// representation; these compact records intentionally contain only the
    /// library/article/section identity needed to answer "where did this come
    /// from?" in the normal chat UI.
    public var groundingSources: [GroundingSource] = []
    /// Factual prose consists of complete excerpts from retrieved ZIM text.
    public var usesSourceExcerpts: Bool = false
    /// Deterministic per-sentence alignment of the reply against the exact
    /// retrieved source passages (AnswerAttribution). A nil match means the
    /// sentence is not an exact source excerpt; lexical similarity alone
    /// does not establish that a claim follows from the source.
    public var sentenceAttributions: [SentenceAttribution] = []
    /// BCP-47 language of verbatim archive text in this message (set when a
    /// non-English ZIM's article is narrated). nil means assistant prose in
    /// English. Voice mode uses it to avoid reading foreign text with an
    /// English-only neural voice (SpeechLanguagePolicy).
    public var speechLanguage: String?

    public init(id: UUID = UUID(), role: Role, text: String = "",
                toolCalls: [ToolCallTrace] = [],
                startedAt: Date? = nil, finishedAt: Date? = nil,
                modelContext: String? = nil) {
        self.id = id
        self.role = role
        self.text = text
        self.modelContext = modelContext
        self.toolCalls = toolCalls
        self.startedAt = startedAt
        self.finishedAt = finishedAt
    }

    /// Approved assistant text retained before host-generated suggestions or
    /// clarification appendices. Raw model drafts must never be stored here:
    /// this field is included in subsequent provider prompts.
    public var rawAssistantText: String?

    /// Exact text inserted into the provider transcript. The UI and user
    /// history continue to expose only `text`.
    public var modelText: String {
        if role == .assistant, let raw = rawAssistantText, !raw.isEmpty {
            return raw
        }
        guard role == .user,
              let modelContext,
              !modelContext.isEmpty
        else { return text }
        return modelContext + "\n\n=== User request ===\n" + text
    }

    public var elapsed: TimeInterval? {
        guard let s = startedAt, let f = finishedAt else { return nil }
        return max(0, f.timeIntervalSince(s))
    }
}

public struct GroundingSource: Hashable, Sendable {
    public enum Kind: String, Hashable, Sendable {
        case wikipedia = "Wikipedia"
        case streetZIM = "StreetZIM"
    }

    public let kind: Kind
    public let title: String
    public let section: String?
    public let library: String?

    public init(
        kind: Kind,
        title: String,
        section: String? = nil,
        library: String? = nil
    ) {
        self.kind = kind
        self.title = title
        self.section = section
        self.library = library
    }
}

extension ChatMessage.Role {
    var asChatTurnRole: ChatTurn.Role {
        switch self {
        case .user:      return .user
        case .assistant: return .assistant
        case .tool:      return .tool
        case .system:    return .system
        }
    }
}

public struct ToolCallTrace: Identifiable, Equatable, Sendable {
    public let id = UUID()
    public let name: String
    public let arguments: String    // JSON-encoded
    /// JSON the model actually sees — polylines summarized, long text
    /// truncated, etc. Used by the debug/tool-trace UI.
    public let result: String
    /// JSON of the full untrimmed tool output. For routing tools, this
    /// carries the complete `polyline`/`roads`/`turn_by_turn` — needed by
    /// `RouteMapView` to draw an actual map without a re-dispatch.
    public let rawResult: String
    public let error: String?

    public init(
        name: String,
        arguments: String,
        result: String,
        rawResult: String? = nil,
        error: String? = nil
    ) {
        self.name = name
        self.arguments = arguments
        self.result = result
        self.rawResult = rawResult ?? result
        self.error = error
    }

    public var succeeded: Bool { error == nil }
}
