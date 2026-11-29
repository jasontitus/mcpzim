// SPDX-License-Identifier: MIT
//
// Cheap heuristic classifier that slots a user turn into one of four
// buckets. Purpose for now is observability — ChatSession logs the
// classification into the debug pane so we can calibrate before
// wiring it into the retrieval depth decision (Phase 2b) and
// map-reduce synthesis path (Phase 2c).
//
// Deliberately keyword-based, not model-backed:
//   * Runs in microseconds, no token cost.
//   * Deterministic + easy to unit-test.
//   * Caller can always override / ignore.

import Foundation

public enum QueryComplexity: String, Sendable, Equatable {
    /// Routing / "what's around X" / local-geography questions —
    /// these should go through streetzim tools, not Wikipedia.
    case navigational
    /// Short, single-fact lookup — one Wikipedia lead section or
    /// infobox is plenty. "Who was Marie Curie?", "When was the War
    /// of 1812?"
    case factoid
    /// "Tell me about X" / "what is X" — benefits from 2–3 sections
    /// of a single article.
    case topical
    /// "Explain how X works" / "compare X and Y" — needs multi-
    /// article or multi-section synthesis. Phase 2c will route this
    /// through a map-reduce summary pass.
    case explanatory
}

extension QueryComplexity {
    /// Whether the words before a trailing "nearby" ask for places: an
    /// existential/"any" search ("is there a…", "are there any…", "any…"),
    /// a known place category ("pharmacy", "where is a bakery"), or
    /// "anything / something (interesting)".
    /// "which galaxies are", "is the andromeda galaxy", "who is": a question
    /// about a thing, where a trailing "nearby" is not a map search.
    static func isNonPlaceQuestionSubject(_ subject: String) -> Bool {
        let s = subject.trimmingCharacters(in: .whitespaces)
        return s.range(of: #"^(?:which|who|what)\b.*\b(?:is|are|was|were)$|^(?:is|are|was|were)\s+(?:the|it|this|that|he|she|they|we|you)\b|^who\b"#,
                       options: .regularExpression) != nil
    }

    static func isPlaceSearchSubject(_ subject: String) -> Bool {
        let s = subject.trimmingCharacters(in: .whitespaces)
        guard !s.isEmpty else { return false }
        let range = { (pattern: String) in
            s.range(of: pattern, options: .regularExpression) != nil
        }
        // "is there parking", "are there any toilets": an existential "there".
        if range(#"^(?:is|are)\s+there\s+\S"#) { return true }
        if range(#"^any\b"#) { return true }
        // "what's close to me" / "what is nearby".
        if range(#"^what(?:'s|\s+is)$"#) { return true }
        if range(#"^(?:(?:is|are)\s+there\s+)?(?:anything|something)(?:\s+(?:interesting|fun|cool|notable|to\s+(?:see|do)))?$"#) {
            return true
        }
        return IntentRouter.placeCategoryFollowup(s) != nil
    }
}

public extension QueryComplexity {
    static func classify(_ text: String) -> QueryComplexity {
        let lower = text.lowercased()
        let trimmed = lower.trimmingCharacters(in: .whitespacesAndNewlines)

        // Navigational first — strongest signal and also the one
        // where misclassifying wastes the most effort (spinning up
        // Wikipedia retrieval for "how do I get to X").
        let navigationalSignals = [
            "route", "directions", "how do i get", "how do i drive",
            "get to ", "get from ", "near here", "near me",
            "around here", "around me", "where i am", "my location",
            "local story", "local stories",
            "what's around", "whats around", "what is around",
            "what's in ", "whats in ", "what is in ",
            "what's nearby", "whats nearby", "what is nearby",
            "nearest ", "closest ", "how long until",
            "how long does it take",
            // Common OSM-category drill-ins we handle via near_places.
            "bars near", "bars around", "bars in ",
            "cafes near", "cafes around", "cafes in ",
            "restaurants near", "restaurants around", "restaurants in ",
            "museums near", "museums around", "museums in ",
            "coffee near", "coffee in ",
        ]
        if navigationalSignals.contains(where: { lower.contains($0) }) {
            return .navigational
        }
        // "Is there a coffee shop nearby?" / "pharmacy close by" — the
        // router answers these from GPS, so they must trigger the location
        // request. Only a trailing phrase whose subject is a place search
        // counts: "which galaxies are nearby", "is the Andromeda galaxy
        // nearby" and "who is close to me" are not map queries, and making
        // them navigational cost a permission prompt, a GPS wait and, with
        // no fix, a "no location" reply instead of an answer.
        let bare = trimmed.trimmingCharacters(in: CharacterSet(charactersIn: "?.!"))
        if bare == "nearby" { return .navigational }
        for suffix in [" nearby", " near by", " close by", " close to me"]
            where bare.hasSuffix(suffix) {
            let subject = String(bare.dropLast(suffix.count))
            // Anything else ending in "nearby" ("pizza nearby", "find a
            // pharmacy close to me", "things to do nearby") is a map query;
            // only a question ABOUT something ("which galaxies are …", "is
            // the andromeda galaxy …", "who is …") is not.
            if isPlaceSearchSubject(subject) || !isNonPlaceQuestionSubject(subject) {
                return .navigational
            }
        }

        // Explanatory signals: multi-step reasoning or multi-entity
        // synthesis, typically answerable only by reading across
        // sections or articles.
        let explanatorySignals = [
            "explain ", "explain how", "explain why",
            "how does ", "how do ",
            "why does ", "why do ", "why did ", "why is ", "why are ", "why was ",
            "compare ", "contrast ", "difference between",
            "describe how", "describe why",
            "what caused", "what led to", "how did ",
            "what's the difference", "whats the difference",
        ]
        if explanatorySignals.contains(where: { lower.contains($0) }) {
            return .explanatory
        }

        // Factoid: short query with a direct "who/when/where/what-
        // year/what-date" opener.
        if trimmed.count < 70 {
            let factoidStarters = [
                "who ", "who was", "who is ", "who were",
                "when ", "when was", "when did", "when is",
                "where ", "where is ", "where was ",
                "what year", "what date", "how many ", "how much ",
            ]
            if factoidStarters.contains(where: { trimmed.hasPrefix($0) }) {
                return .factoid
            }
        }

        // Everything else — "tell me about X", "what is X", open-
        // ended informational — falls into topical.
        return .topical
    }
}
