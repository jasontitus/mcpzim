// SPDX-License-Identifier: MIT
//
// Deterministic coreference for conversational follow-ups.
//
// `TOOL_DESIGN.md` is explicit that the on-device 4B model is BAD at
// multi-hop reasoning and at "picking the best hit vs. the first". Resolving
// what "it" / "the second one" / "the older church" refers to is exactly
// that kind of brittle reasoning — so we do it in Swift against the
// `ConversationFocus`, not in the model's head.
//
// Given the raw user turn and the current focus, `resolve` returns a
// `ResolvedReference`:
//   * `binding`        — the specific entity (or list slot) the turn refers
//                        to, or `.none` for a fresh query, or `.ambiguous`
//                        when a descriptive selector matches several items.
//   * `rewrittenQuery` — the user text with the referent substituted in
//                        ("who built it" → "who built Stanford Memorial
//                        Church"), so a downstream fetch hits the right
//                        article.
//   * `isContinuation` — whether this reads as a follow-up at all (drives
//                        whether the router should consult the focus before
//                        its stateless patterns).
//
// Pure text-in / value-out: no UI, no tool dispatch, no ZIM access.

import Foundation

public struct ResolvedReference: Equatable, Sendable {
    public enum Binding: Equatable, Sendable {
        /// Fresh query — no anaphora; the router should use its stateless
        /// patterns / the LLM as today.
        case none
        /// Bound to a specific known entity (a pronoun, an elliptical
        /// subject, or a unique descriptive selector).
        case entity(FocusEntity)
        /// Bound to an open drift thread the assistant just offered — accepted
        /// with a bare "yes"/"sure" or named ("the war it's named after").
        /// Carried as a promoted `FocusEntity` so it dispatches like any other
        /// bound subject (the host needs no new case).
        case thread(FocusEntity)
        /// Bound to a slot in `focus.lastList` ("the second one").
        case listSelection(index: Int, entity: FocusEntity)
        /// A descriptive selector ("the old one") matched multiple list
        /// items — the host should ask which, not guess.
        case ambiguous([FocusEntity])
    }

    public var binding: Binding
    public var rewrittenQuery: String
    public var isContinuation: Bool

    public init(binding: Binding, rewrittenQuery: String, isContinuation: Bool) {
        self.binding = binding
        self.rewrittenQuery = rewrittenQuery
        self.isContinuation = isContinuation
    }

    /// The single entity this reference resolves to, if unambiguous.
    public var boundEntity: FocusEntity? {
        switch binding {
        case .entity(let e): return e
        case .thread(let e): return e
        case .listSelection(_, let e): return e
        case .none, .ambiguous: return nil
        }
    }
}

public enum ReferenceResolver {

    /// Pronouns that point at a single prior subject.
    private static let singularPronouns: Set<String> = [
        "it", "its", "it's", "that", "this", "he", "him", "his",
        "she", "her", "hers", "they", "them", "their", "theirs",
        "those", "these",
    ]

    /// The possessive subset. These routinely appear in turns that NAME
    /// their own subject ("tell me about Vladimir Putin and HIS early
    /// life") — binding them to the prior focus entity hijacks an
    /// explicit fresh query (real capture 2026-07-01: turn 2
    /// re-dispatched turn 1's failed title because "his" bound to it).
    private static let possessivePronouns: Set<String> = [
        "his", "her", "its", "their", "hers", "theirs",
    ]

    /// Words that, leading a short turn, signal "keep going on what we were
    /// just discussing" even without an explicit pronoun.
    private static let continuationOpeners: [String] = [
        "and", "but", "so", "then", "also", "plus", "ok", "okay",
        "what about", "how about", "what else", "anything else",
        "more", "tell me more", "more about", "more on", "go on",
        "keep going", "continue", "and what", "and how", "what's next",
        "whats next", "next",
    ]

    /// Bare yes-class turns that ACCEPT an offer. Deliberately excludes
    /// "go on"/"more"/"continue" (those mean "more about the CURRENT subject",
    /// handled by the elliptical path) — only turns with no standalone subject
    /// reading, so "yes"/"sure" bind to the offered thread instead of being
    /// rewritten into a nonsense "yes <subject>" query.
    private static let bareAffirmatives: Set<String> = [
        "yes", "yeah", "yep", "yup", "yes please", "ok sure", "sure",
        "ok", "okay", "okey", "ok then", "alright", "all right",
        "do it", "please do", "go for it", "sounds good", "why not",
        "let's", "lets", "let's hear it", "lets hear it",
    ]

    /// Bare elliptical question stems — a question with no subject of its own,
    /// which therefore inherits the active entity. "who built it" already has
    /// a pronoun; these are the *subjectless* ones ("how old", "when", "why").
    private static let ellipticalStems: [String] = [
        "why", "how", "when", "where", "who", "what",
        "how old", "how big", "how far", "how tall", "how long",
        "how come", "what for", "what year", "by whom",
    ]

    /// Vocabulary of ATTRIBUTE questions — "what is the most recent
    /// version?" asks about a property of the subject under discussion,
    /// never about a topic literally titled "the most recent version"
    /// (real capture 2026-07-19: that phrase was dispatched as an article
    /// title and search-rescued to "Versioning file system"; "the current
    /// version" landed on the Nicene Creed). A subject phrase counts as
    /// attribute-shaped when it leads with "the"/"its" and carries a
    /// superlative/selector or ends in a property noun.
    public static let attributeMarkers: Set<String> = [
        "most", "latest", "newest", "current", "recent", "first", "last",
        "original", "next", "previous", "earliest", "biggest", "largest",
        "smallest", "cheapest", "fastest", "best", "worst", "top",
    ]
    public static let attributeNouns: Set<String> = [
        "version", "versions", "model", "models", "release", "releases",
        "generation", "update", "edition", "price", "cost", "size", "name",
        "date", "year", "number", "capacity", "resolution", "os",
        "weight", "speed", "one", "ones",
    ]

    /// True when `phrase` (lowercased, no trailing punctuation) reads as an
    /// attribute question about an implicit subject rather than a topic of
    /// its own.
    public static func isAttributePhrase(_ phrase: String) -> Bool {
        let toks = phrase.split(separator: " ").map(String.init)
        guard let first = toks.first, first == "the" || first == "its",
              toks.count >= 2 else { return false }
        let content = Array(toks.dropFirst())
        return content.contains(where: { attributeMarkers.contains($0) })
            || attributeNouns.contains(content.last ?? "")
    }

    /// Ordinal words → zero-based list index.
    private static let ordinals: [String: Int] = [
        "first": 0, "1st": 0, "one": 0,
        "second": 1, "2nd": 1, "two": 1,
        "third": 2, "3rd": 2, "three": 2,
        "fourth": 3, "4th": 3, "four": 3,
        "fifth": 4, "5th": 4, "five": 4,
    ]

    public static func resolve(
        _ raw: String,
        focus: ConversationFocus
    ) -> ResolvedReference {
        let text = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "?.!"))
        let lower = text.lowercased()
        let words = lower.split(whereSeparator: { $0 == " " }).map(String.init)
        let wordCount = words.count

        let opener = continuationOpeners.first { startsWithWord(lower, $0) }
        // A relative "that" ("the bridge THAT collapsed in Baltimore") opens
        // a clause about the turn's own subject; it is not an anaphor.
        let hasPronoun = words.indices.contains {
            singularPronouns.contains(words[$0]) && !isRelativeThat(words, at: $0)
        }
        let isShort = wordCount > 0 && wordCount <= 6
        // A turn is a continuation if it's a short opener, carries a pronoun,
        // names a list slot, or is a subjectless elliptical question.
        var isContinuation = (opener != nil) || hasPronoun

        // ---- 0. Accept an offered thread ("yes", "sure") -------------------
        // After the assistant offered "want to hear about X?", a bare
        // affirmative picks the lead drift thread. Gated on an open offer so a
        // stray "ok"/"sure" with nothing offered still falls through to the
        // subject-continuation logic below.
        if !focus.openThreads.isEmpty, bareAffirmatives.contains(lower) {
            let t = focus.openThreads[0]
            return ResolvedReference(
                binding: .thread(t.asEntity(turn: focus.turn)),
                rewrittenQuery: "tell me about \(t.label)",
                isContinuation: true
            )
        }

        // ---- 1. List selection ("the second one", "the other one") --------
        if !focus.lastList.isEmpty {
            if let sel = resolveListSelection(lower, words: words, focus: focus) {
                return ResolvedReference(
                    binding: sel,
                    rewrittenQuery: rewrite(text, with: boundName(of: sel)),
                    isContinuation: true
                )
            }
        }

        // ---- 1b. Name pick from the last list ------------------------------
        // After a disambiguation / list offer, users often say the NAME,
        // usually wrapped in an affirmative: "Yes - gravitational waves"
        // (real capture 2026-07-02 — it fell through to the pinned
        // discussion and re-answered from the WRONG article). A unique
        // stemmed content-word match against an item's name binds it.
        //
        // Name and descriptive picks (1b, 2) only apply while the list is
        // still the thing in hand. Unlike an ordinal ("the third one"), a
        // bare noun ("tell me about the chapel") is an ordinary topic
        // request once the conversation has moved on: two turns after
        // "churches near me", it must not reopen King's Chapel.
        let listInHand = focus.listIsInHand
        if listInHand {
            if let pick = namePick(words: words, focus: focus) {
                return ResolvedReference(
                    binding: pick,
                    rewrittenQuery: "tell me about \(boundName(of: pick))",
                    isContinuation: true
                )
            }
        }

        // ---- 2. Descriptive selector ("the older one", "the church") ------
        // Match "the <noun>" anywhere in the turn, so "tell me about the
        // cathedral" works, not just turns that literally start with "the".
        if words.contains("the"), listInHand {
            let matches = descriptiveMatches(words, focus: focus)
            if matches.count == 1 {
                return ResolvedReference(
                    binding: .entity(matches[0]),
                    rewrittenQuery: rewrite(text, with: matches[0].name),
                    isContinuation: true
                )
            } else if matches.count > 1 {
                return ResolvedReference(
                    binding: .ambiguous(matches),
                    rewrittenQuery: text,
                    isContinuation: true
                )
            }
            // 0 matches: fall through — "the X" may be a fresh topic.
        }

        // ---- 2a. Locative "there" → most-recent place --------------------
        // "what's near there?", "how far from there?" — anaphoric "there"
        // points at the last place we have coordinates for (a routed
        // destination, a what_is_here spot), so continuationIntent can route
        // from/around it. Gated on a locational cue so "are we there yet?"
        // doesn't bind. ("here" is deictic — left to the GPS-based what_is_here
        // / near-me paths.)
        // Existential "is there a coffee shop nearby?" / "are there any
        // pharmacies around?" asks about the user's surroundings; it is not
        // the locative "there". Only a turn with a SECOND "there" ("is there
        // a cafe near there?") still points at the remembered place.
        let thereCount = words.filter { $0 == "there" }.count
        let existentialThere = thereCount == 1 && firstMatch(lower, pattern:
            #"\b((?:is|are|was|were|will)\s+there|there\s+(?:is|are|was|were))\b"#) != nil
        if words.contains("there"), !existentialThere {
            let locational = ["near", "around", "nearby", "close", "how far",
                              "distance", "how long", "walk", "drive",
                              "directions", "route", "get to", "get there",
                              "take me there", "navigate there"]
            // "Take me there" / "how do I get there" mean the subject in
            // hand. When that subject is a topic read after an older place
            // (the Eiffel Tower article after a Starbucks search), routing to
            // the older place is the wrong trip — leave the turn to the model.
            let travelCue = ["get there", "take me there", "navigate there"]
                .contains(where: { lower.contains($0) })
            let topicInHand = focus.primaryEntity.map { $0.kind != .place } ?? false
            if locational.contains(where: { lower.contains($0) }),
               !(travelCue && topicInHand),
               let place = focus.mostRecent(kind: .place) {
                return ResolvedReference(
                    binding: .entity(place),
                    rewrittenQuery: text,
                    isContinuation: true
                )
            }
        }

        // ---- 2b. Named drift thread ("the war", "the bridge it crosses") --
        // When threads are open and there is NO on-screen list to pick from,
        // a content-word hit on a unique thread label binds to that thread.
        // (With a list present, selectors mean list items — handled above; a
        // populated list also makes article-style drift threads unlikely.)
        // Gated on NO list at all, not merely no list in hand: most walking
        // sessions start with a places search, and enabling thread matching
        // two turns after it let "tell me about napoleon" hijack to the
        // "Napoleon III" thread.
        if focus.lastList.isEmpty, !focus.openThreads.isEmpty,
           let t = matchOpenThread(words: words, focus: focus) {
            return ResolvedReference(
                binding: .thread(t.asEntity(turn: focus.turn)),
                rewrittenQuery: "tell me about \(t.label)",
                isContinuation: true
            )
        }

        // ---- 2c. Attribute question → primary entity ----------------------
        // "What is the most recent version?" / "what's the price?" — the
        // subject phrase after the interrogative is attribute-shaped, so it
        // asks about the CURRENT subject. Guard on no proper noun beyond the
        // sentence-initial word (raw capitalisation is the signal), so
        // "What is the Nicene Creed?" still routes as a fresh topic.
        if let primary = focus.primaryEntity,
           let m = firstMatch(lower, pattern:
            #"^(?:what(?:'s| is| are)|which is|which one is)\s+((?:the|its)\s+.+)$"#),
           Self.isAttributePhrase(m),
           !hasProperNounBeyondFirstWord(raw)
        {
            return ResolvedReference(
                binding: .entity(primary),
                rewrittenQuery: "\(text) of \(primary.name)",
                isContinuation: true
            )
        }

        // ---- 3. Pronoun → primary entity ----------------------------------
        // Possessives only bind when nothing content-like precedes them:
        // "what's his name?" binds; "tell me about Vladimir Putin and his
        // early life" names its own subject and must fall through to the
        // stateless patterns.
        if hasPronoun, let primary = focus.primaryEntity,
           !possessiveWithOwnSubject(words) {
            return ResolvedReference(
                binding: .entity(primary),
                rewrittenQuery: rewrite(text, with: primary.name),
                isContinuation: true
            )
        }

        // ---- 4. Subjectless elliptical question → primary entity ----------
        // "why?", "how old?", "and?" carry no subject of their own. If we have
        // an active entity and the turn is short, bind it. Small talk
        // addressed to the assistant ("who are you?", "what can you do?")
        // is not an elliptical question about the subject.
        if isShort, let primary = focus.primaryEntity,
           !addressesAssistant(lower) {
            let isElliptical = ellipticalStems.contains { startsWithWord(lower, $0) }
                || opener != nil
            // Guard: a short turn that introduces its OWN proper subject
            // ("Marie Curie?") is not elliptical — only bind when the turn is
            // an opener/stem with no trailing proper-noun subject of its own.
            if isElliptical, !introducesOwnSubject(words) {
                isContinuation = true
                return ResolvedReference(
                    binding: .entity(primary),
                    rewrittenQuery: appendSubject(text, primary.name),
                    isContinuation: true
                )
            }
        }

        return ResolvedReference(
            binding: .none,
            rewrittenQuery: text,
            isContinuation: isContinuation
        )
    }

    // MARK: - List selection

    private static func resolveListSelection(
        _ lower: String, words: [String], focus: ConversationFocus
    ) -> ResolvedReference.Binding? {
        let list = focus.lastList

        // "the other one" / "the other" — only well-defined for a 2-item list.
        if lower.contains("the other") {
            guard list.count == 2 else { return nil }
            guard let primaryKey = focus.primaryEntity?.matchKey,
                  list.contains(where: { $0.matchKey == primaryKey }),
                  let other = list.first(where: { $0.matchKey != primaryKey }),
                  let idx = list.firstIndex(of: other)
            else { return nil }
            return .listSelection(index: idx, entity: other)
        }

        // "the last one".
        if isOrdinalSelection(lower, word: "last"), let last = list.last {
            return .listSelection(index: list.count - 1, entity: last)
        }

        // "number 3" / "#2".
        if let m = firstMatch(lower, pattern: #"(?:number|#)\s*(\d+)"#),
           let n = Int(m), n >= 1, n <= list.count {
            return .listSelection(index: n - 1, entity: list[n - 1])
        }

        // Ordinal word, but only when it's used as a selector ("the second
        // one", "second", "the 2nd") — require the word to be present as a
        // standalone token and the turn to read like a pick, not a fresh
        // topic that merely contains an ordinal ("first world war").
        for (word, idx) in ordinals {
            guard words.contains(word) else { continue }
            let looksLikePick = isOrdinalSelection(lower, word: word)
            guard looksLikePick, idx < list.count else { continue }
            return .listSelection(index: idx, entity: list[idx])
        }

        return nil
    }

    /// A turn whose content words all appear (stemmed) in exactly ONE
    /// list item's name is a pick of that item. "Yes - gravitational
    /// waves" → item "Gravitational wave"; a turn with extra content
    /// ("what did Einstein say about gravitational waves") does NOT
    /// bind — "einstein"/"say" aren't in the name.
    private static func namePick(
        words: [String], focus: ConversationFocus
    ) -> ResolvedReference.Binding? {
        let functional: Set<String> = stopwords
            .union(singularPronouns)
            .union(["yes", "yeah", "yep", "yup", "sure", "okay", "please",
                    "want", "hear", "tell", "about", "more", "why", "how",
                    "when", "where", "who", "what", "does", "did", "are",
                    "was", "were", "and", "but", "then", "mean", "meant"])
        let content = words.filter { !functional.contains($0) && $0.count >= 3 }
        guard !content.isEmpty else { return nil }
        func stem(_ w: String) -> String {
            for suffix in ["es", "s"] where w.hasSuffix(suffix) {
                let s = String(w.dropLast(suffix.count))
                if s.count >= 4 { return s }
            }
            return w
        }
        let contentStems = content.map(stem)
        let matches = focus.lastList.enumerated().filter { _, item in
            let nameToks = Set(
                item.name.lowercased()
                    .components(separatedBy: CharacterSet.alphanumerics.inverted)
                    .filter { $0.count >= 3 }
                    .map(stem)
            )
            return contentStems.allSatisfy { nameToks.contains($0) }
        }
        guard matches.count == 1, let (idx, item) = matches.first else { return nil }
        return .listSelection(index: idx, entity: item)
    }

    // MARK: - Descriptive selection

    /// Match "the <descriptor> [one]" against the list by token overlap with
    /// each item's label. "the older church" matches items whose label
    /// contains "church"; the descriptor "older" is a hint we currently use
    /// only to disambiguate when the noun alone is unique.
    private static func descriptiveMatches(
        _ words: [String], focus: ConversationFocus
    ) -> [FocusEntity] {
        // Take the noun phrase that follows the FIRST "the" — that's the
        // descriptor ("...the cathedral", "...the older church"). Drop a
        // trailing "one"/"ones".
        guard let theIdx = words.firstIndex(of: "the") else { return [] }
        var toks = Array(words[(theIdx + 1)...])
        if toks.last == "one" || toks.last == "ones" { toks.removeLast() }
        let content = toks.filter { !stopwords.contains($0) && $0.count >= 3 }
        guard !content.isEmpty else { return [] }
        let matches = focus.lastList.filter { item in
            let label = Set(item.name.lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted))
            // A shared country/name token must not hijack a corrected title.
            // "the grand duchy of Lithuania" is not a selector for either
            // "List of wars involving Lithuania" or its Commonwealth list.
            return content.allSatisfy { tok in
                label.contains(tok) || label.contains(tok + "s") || label.contains(tok + "es")
            }
        }
        return matches
    }

    private static let stopwords: Set<String> = [
        "the", "a", "an", "one", "ones", "of", "in", "on", "at",
        "older", "newer", "old", "new", "bigger", "smaller", "big",
        "small", "first", "last", "other", "that", "this",
    ]

    // MARK: - Clarification answers

    /// Resolve the user's ANSWER to a disambiguation question the host just
    /// asked ("Which one do you mean — War of 1812 or Capital punishment by
    /// the United States military § War of 1812/Creek War?"). Deterministic
    /// and candidates-only — the wider focus never participates, so a reply
    /// can't rebind to something we didn't offer.
    ///
    /// Shapes, in order:
    ///   1. Negation — "not the one about capital punishment" excludes every
    ///      candidate the negated words name; a single survivor binds.
    ///   2. Exact name — "The war of 1812" (leading-article and punctuation
    ///      insensitive; a section-qualified candidate also matches on its
    ///      article half before "§").
    ///   3. Positional — "the first one", "number 2".
    ///   4. Unique token pick — the reply's content words all appear in
    ///      exactly one candidate's name.
    ///
    /// Device capture 2026-08-03: the exact-title reply "The war of 1812"
    /// re-triggered the SAME clarification, because the general `namePick`
    /// demands a unique token-subset match and BOTH candidates contain
    /// war + 1812. Exactness must outrank containment when the user is
    /// answering the question we asked.
    public static func clarificationPick(
        _ raw: String, candidates: [FocusEntity]
    ) -> FocusEntity? {
        guard candidates.count > 1 else { return candidates.first }
        let text = raw
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: "?.!,"))
        let lower = text.lowercased()

        func stem(_ w: String) -> String {
            for suffix in ["es", "s"] where w.hasSuffix(suffix) {
                let s = String(w.dropLast(suffix.count))
                if s.count >= 4 { return s }
            }
            return w
        }
        func tokens(_ s: String) -> [String] {
            s.lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { !$0.isEmpty }
        }
        let leadJunk: Set<String> = [
            "yes", "yeah", "yep", "yup", "sure", "okay", "ok", "please",
            "i", "mean", "meant", "the", "a", "an",
        ]
        func articleTitle(_ name: String) -> String {
            name.split(separator: "§").first
                .map { $0.trimmingCharacters(in: .whitespaces) } ?? name
        }

        // 1. Negation. Runs first: "not the ONE about X" must never read
        // as an ordinal pick of item one.
        if lower.hasPrefix("not ") || lower.hasPrefix("no ")
            || lower.hasPrefix("no, ") || lower.contains(" not the ") {
            let junk: Set<String> = leadJunk.union([
                "not", "no", "one", "ones", "about", "that", "this", "it",
                "them", "those",
            ])
            let negStems = tokens(lower).filter { !junk.contains($0) }.map(stem)
            if !negStems.isEmpty {
                let survivors = candidates.filter { c in
                    let nameStems = Set(tokens(c.name).map(stem))
                    return !negStems.allSatisfy { nameStems.contains($0) }
                }
                if survivors.count == 1 { return survivors[0] }
            }
            return nil
        }

        // 2. Exact name / exact article half.
        var replyToks = tokens(lower)
        while let f = replyToks.first, leadJunk.contains(f) {
            replyToks.removeFirst()
        }
        if !replyToks.isEmpty {
            func normalized(_ s: String) -> [String] {
                var t = tokens(s)
                if let f = t.first, ["the", "a", "an"].contains(f) {
                    t.removeFirst()
                }
                return t
            }
            let exact = candidates.filter {
                normalized($0.name) == replyToks
                    || normalized(articleTitle($0.name)) == replyToks
            }
            if exact.count == 1 { return exact[0] }
        }

        // 3. Positional. Word-number aliases ("one", "two") are excluded on
        // purpose — they collide with ordinary prose ("the one about…").
        if let m = firstMatch(lower, pattern: #"(?:number|#)\s*(\d+)"#),
           let n = Int(m), n >= 1, n <= candidates.count {
            return candidates[n - 1]
        }
        let positional: [String: Int] = [
            "first": 0, "1st": 0, "second": 1, "2nd": 1, "third": 2, "3rd": 2,
        ]
        let words = lower.split(separator: " ").map(String.init)
        for (word, idx) in positional where words.contains(word) {
            let looksLikePick = isOrdinalSelection(lower, word: word)
            if looksLikePick, idx < candidates.count { return candidates[idx] }
        }

        // 4. Unique token pick, scoped to the offered candidates.
        let contentStems = replyToks
            .filter { $0.count >= 3 && !stopwords.contains($0) }
            .map(stem)
        if !contentStems.isEmpty {
            let matches = candidates.filter { c in
                let nameStems = Set(tokens(c.name).map(stem))
                return contentStems.allSatisfy { nameStems.contains($0) }
            }
            if matches.count == 1 { return matches[0] }
        }
        return nil
    }

    /// The candidate whose normalized name — or article half before "§" —
    /// appears verbatim as a contiguous token run inside the turn. Unlike
    /// `clarificationPick` (which resolves an ANSWER to a question we
    /// asked), this asks whether a fresh turn simply NAMES one of the
    /// things a stale list offered: "What was the cause of the war of
    /// 1812 in North America?" names The War of 1812 outright, and
    /// asking "which one do you mean?" against a leftover disambiguation
    /// list was the field re-ask loop (2026-08-03). When several
    /// candidates match, the strictly longest name wins; a tie stays
    /// ambiguous and returns nil.
    public static func namedCandidate(
        in raw: String, candidates: [FocusEntity]
    ) -> FocusEntity? {
        func tokens(_ s: String) -> [String] {
            s.lowercased()
                .components(separatedBy: CharacterSet.alphanumerics.inverted)
                .filter { !$0.isEmpty }
        }
        func stripArticle(_ t: [String]) -> [String] {
            if let f = t.first, ["the", "a", "an"].contains(f) {
                return Array(t.dropFirst())
            }
            return t
        }
        func containsRun(_ haystack: [String], _ needle: [String]) -> Bool {
            guard !needle.isEmpty, needle.count <= haystack.count else {
                return false
            }
            for start in 0 ... (haystack.count - needle.count) {
                if Array(haystack[start ..< start + needle.count]) == needle {
                    return true
                }
            }
            return false
        }
        let turnToks = tokens(raw)
        var best: (entity: FocusEntity, length: Int)?
        var tie = false
        for c in candidates {
            let full = stripArticle(tokens(c.name))
            let half = stripArticle(tokens(
                c.name.split(separator: "§").first.map(String.init) ?? c.name))
            var matched = 0
            // Single-token names ("Paris") are too easy to hit inside an
            // unrelated sentence; require two tokens of evidence.
            if full.count >= 2, containsRun(turnToks, full) {
                matched = full.count
            } else if half.count >= 2, half != full,
                      containsRun(turnToks, half) {
                matched = half.count
            }
            guard matched > 0 else { continue }
            if let b = best {
                if matched > b.length {
                    best = (c, matched); tie = false
                } else if matched == b.length {
                    tie = true
                }
            } else {
                best = (c, matched)
            }
        }
        if tie { return nil }
        return best?.entity
    }

    // MARK: - Drift-thread selection

    /// Match a turn naming an open drift thread ("the war", "tell me about the
    /// cathedral") against `focus.openThreads` by content-word overlap with
    /// each thread's label (+ optional gloss). Returns the thread only on a
    /// UNIQUE hit — ambiguity falls through. Function/question words are
    /// stripped so elliptical stems ("how old?", "how big?") never spuriously
    /// match a label.
    private static func matchOpenThread(
        words: [String], focus: ConversationFocus
    ) -> DiscoveryThread? {
        var toks = words
        let hasSelectorThe = toks.contains("the")
        if let i = toks.firstIndex(of: "the") { toks = Array(toks[(i + 1)...]) }
        if toks.last == "one" || toks.last == "ones" { toks.removeLast() }
        let functional: Set<String> = stopwords
            .union(singularPronouns)
            .union(["why", "how", "when", "where", "who", "what", "is", "are",
                    "was", "were", "did", "does", "do", "and", "but", "so",
                    "then", "about", "me", "tell", "more", "ok", "okay",
                    "yes", "sure", "please", "hear", "want", "let's", "lets"])
        let content = toks.filter { !functional.contains($0) && $0.count >= 3 }
        guard !content.isEmpty else { return nil }
        func tokens(_ s: String) -> [String] {
            s.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "'" })
                .map(String.init)
        }
        // Whole tokens, with a plural either way ("war"/"wars"): a substring
        // test let "paris" match inside unrelated words.
        func hasToken(_ word: String, in hay: [String]) -> Bool {
            hay.contains { $0 == word || $0 == word + "s" || word == $0 + "s" }
        }
        let matches = focus.openThreads.filter { thread in
            let labelTokens = tokens(thread.label)
            let hay = labelTokens + tokens(thread.note ?? "")
            // A bare name that is only the start of a longer label is a
            // fresh topic, not a pick: "tell me about napoleon" means
            // Napoleon, not the offered "Napoleon III"; "paris" is not
            // "Paris Commune". A selector ("the war") still picks.
            if !hasSelectorThe, content.count == 1,
               labelTokens.first == content[0], labelTokens.count > 1 {
                return false
            }
            // EVERY content word must appear in the label/gloss — a
            // single shared token must not hijack an explicit query.
            // Real capture 2026-07-02: "Tell me about Donald Trump"
            // bound to the offered thread "The Trump Organization" on
            // the word "trump" alone and answered about the company.
            // "the war" ⊆ "War of 1812" still matches; "donald trump"
            // ⊄ "The Trump Organization" no longer does.
            return content.allSatisfy { hasToken($0, in: hay) }
        }
        return matches.count == 1 ? matches[0] : nil
    }

    // MARK: - Rewriting

    /// Replace the first pronoun token in `text` with `name`. Falls back to
    /// the original text when no pronoun is present (the caller then decides
    /// whether to append).
    private static func rewrite(_ text: String, with name: String) -> String {
        let tokens = text.split(separator: " ", omittingEmptySubsequences: false)
            .map(String.init)
        var replaced = false
        var out: [String] = []
        for tok in tokens {
            let bare = tok.lowercased()
                .trimmingCharacters(in: CharacterSet(charactersIn: ",.;:!?"))
            if !replaced, singularPronouns.contains(bare) {
                out.append(name)
                replaced = true
            } else {
                out.append(tok)
            }
        }
        if replaced { return out.joined(separator: " ") }
        return text
    }

    /// Attach `name` as the subject of a subjectless question:
    /// "how old" → "how old is <name>"; "why" → "why <name>";
    /// "more" → "tell me more about <name>".
    private static func appendSubject(_ text: String, _ name: String) -> String {
        let lower = text.lowercased()
        if lower.hasPrefix("more") || lower.contains("tell me more")
            || lower == "go on" || lower == "keep going" || lower == "continue" {
            return "tell me more about \(name)"
        }
        if lower.hasPrefix("how ") || lower == "how" {
            // "how old" → "how old is X"; keep the user's adjective.
            return "\(text) is \(name)"
        }
        if lower.hasPrefix("when") || lower.hasPrefix("where") {
            return "\(text) is \(name)"
        }
        return "\(text) \(name)"
    }

    // MARK: - Helpers

    private static func boundName(of binding: ResolvedReference.Binding) -> String {
        switch binding {
        case .entity(let e): return e.name
        case .thread(let e): return e.name
        case .listSelection(_, let e): return e.name
        case .none, .ambiguous: return ""
        }
    }

    /// Heuristic: does this short turn carry its own (capitalised, multi-char)
    /// subject, making it a fresh query rather than an elliptical follow-up?
    /// Works off the RAW words — capitalisation is the signal.
    private static func introducesOwnSubject(_ lowerWords: [String]) -> Bool {
        // Operates on lowercased words, so we can't use capitalisation. Use a
        // content heuristic instead: a noun-bearing token that isn't a
        // function/opener word and is 4+ chars suggests a real subject.
        let functional: Set<String> = singularPronouns
            .union(stopwords)
            .union(["why", "how", "when", "where", "who", "what", "is", "are",
                    "was", "were", "did", "does", "do", "and", "but", "so",
                    "then", "about", "me", "tell", "more", "ok", "okay"])
        return lowerWords.contains { !functional.contains($0) && $0.count >= 4 }
    }

    /// True when the turn's only pronouns are POSSESSIVE and a content
    /// token precedes the first one — i.e. the sentence already names
    /// the subject the possessive refers to ("Vladimir Putin and his
    /// early life"). Non-possessive pronouns ("who built it") and
    /// subject-less possessives ("what's his name?") return false.
    private static func possessiveWithOwnSubject(_ words: [String]) -> Bool {
        let pronounIdxs = words.indices.filter { singularPronouns.contains(words[$0]) }
        guard let firstPronoun = pronounIdxs.first,
              pronounIdxs.allSatisfy({ possessivePronouns.contains(words[$0]) })
        else { return false }
        let functional: Set<String> = singularPronouns
            .union(stopwords)
            .union(["why", "how", "when", "where", "who", "what", "what's",
                    "whats", "who's", "is", "are", "was", "were", "did",
                    "does", "do", "and", "but", "so", "then", "about", "me",
                    "tell", "more", "ok", "okay", "please", "give", "show"])
        return words[..<firstPronoun].contains {
            !functional.contains($0) && $0.count >= 4
        }
    }

    /// Any capitalised token after the sentence-initial word signals a
    /// proper-noun subject ("What is the Nicene Creed?"). Voice dictation
    /// capitalises proper nouns reliably, making raw case a usable signal.
    private static func hasProperNounBeyondFirstWord(_ raw: String) -> Bool {
        let toks = raw.split(whereSeparator: { $0 == " " })
        for tok in toks.dropFirst() {
            if let c = tok.first, c.isUppercase { return true }
        }
        return false
    }

    /// "the bridge THAT collapsed", "the scientist THAT discovered
    /// penicillin": a determiner-led noun phrase, then "that", then more
    /// words. Keeps the demonstrative readings — "who built that", "tell me
    /// about that bridge", "the name of that river".
    /// Only determiner + head noun + "that" counts ("the bridge that…"): a
    /// determiner anywhere further back also caught the demonstrative in
    /// "the story behind that building" and "did the romans build that wall".
    private static func isRelativeThat(_ words: [String], at i: Int) -> Bool {
        guard words[i] == "that", i >= 2, i + 1 < words.count else { return false }
        // Right after a preposition or a verb, "that" is a demonstrative:
        // "the story behind that building", "did the romans build that wall".
        if Self.demonstrativeLeads.contains(words[i - 1]) { return false }
        // Otherwise a determiner shortly before ("the scottish scientist
        // that discovered…", "a big war that started…") marks a relative
        // clause about the user's own subject.
        return words[max(0, i - 4)..<(i - 1)].contains { ["the", "a", "an"].contains($0) }
    }

    private static let demonstrativeLeads: Set<String> = [
        "of", "about", "in", "on", "at", "to", "for", "with", "from", "by", "behind",
        "inside", "near", "under", "over", "into", "through", "across", "around", "beside",
        "is", "was", "did", "does", "do", "build", "built", "take", "took", "see", "saw",
        "visit", "visited", "destroy", "destroyed", "paint", "painted", "find", "found",
        "design", "designed", "own", "owned", "conquer", "conquered", "capture", "captured",
        "abandon", "abandoned", "name", "named", "make", "made", "write", "wrote", "like",
    ]

    /// Small talk addressed to the assistant rather than about the subject.
    private static func addressesAssistant(_ lower: String) -> Bool {
        firstMatch(lower, pattern:
            #"^((?:who|what)\s+are\s+you|how\s+are\s+you|what\s+can\s+you\s+do|what(?:'s|\s+is)\s+your\s+name|who\s+(?:made|built|created|trained)\s+you|are\s+you)\b"#) != nil
    }

    private static func startsWithWord(_ text: String, _ phrase: String) -> Bool {
        if text == phrase { return true }
        return text.hasPrefix(phrase + " ")
    }

    /// Ordinals select an offered/list item only when the whole turn has a
    /// selector shape. A prefix check alone made ordinary prose such as
    /// "first of all" silently pick item zero.
    private static func isOrdinalSelection(_ text: String, word: String) -> Bool {
        let normalized = text.split(whereSeparator: { $0.isWhitespace })
            .joined(separator: " ")
        let selectors = [word, "the \(word)", "\(word) one", "the \(word) one"]
        if selectors.contains(normalized) { return true }

        let wrappers = [
            "tell me about", "tell me more about", "more about", "what about",
            "how about", "show me", "pick", "choose", "open", "read",
            "and", "directions to", "take me to", "navigate to", "route to",
            "get me to", "how do i get to", "how far is", "how far away is",
            "where is", "where's",
        ]
        return wrappers.contains { wrapper in
            selectors.contains { normalized == "\(wrapper) \($0)" }
        }
    }

    private static func firstMatch(_ text: String, pattern: String) -> String? {
        guard let re = RegexCache.shared.compiled(pattern) else { return nil }
        let range = NSRange(text.startIndex..., in: text)
        guard let m = re.firstMatch(in: text, range: range), m.numberOfRanges >= 2,
              let r = Range(m.range(at: 1), in: text) else { return nil }
        return String(text[r])
    }
}
