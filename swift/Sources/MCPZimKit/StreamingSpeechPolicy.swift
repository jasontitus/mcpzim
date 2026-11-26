// SPDX-License-Identifier: MIT
//
// Pure policy for deciding when a growing assistant reply has enough stable
// prose to hand to streaming TTS. Kept in MCPZimKit so sentence/clause
// behavior and memory gating can be tested without AVFoundation or MLX.

import Foundation

public struct StreamingSpeechPrefix: Equatable, Sendable {
    public enum Boundary: Equatable, Sendable {
        case sentence
        case clause
        case softWrap
        case final
    }

    public let text: String
    public let consumedCharacters: Int
    public let boundary: Boundary

    public init(text: String, consumedCharacters: Int, boundary: Boundary) {
        self.text = text
        self.consumedCharacters = consumedCharacters
        self.boundary = boundary
    }
}

public enum StreamingSpeechPolicy {
    /// Return the earliest stable prefix that is useful to synthesize.
    ///
    /// Complete sentences inside the backend window are preferred. With
    /// `allowEarlyClause`, a natural clause boundary after `minimumClause`
    /// characters can start speech sooner; prose without punctuation is
    /// softly wrapped at a word boundary once it reaches `maximumClause`.
    /// Completed replies use the same cap when clause splitting is enabled.
    /// Where speech should continue after the reply text changed under it.
    /// Streaming normally appends, but some turns REPLACE the text — a
    /// narrate pass-through swaps a spoken model preamble ("Let me read
    /// that…") for the article body. Keeping the old character offset then
    /// skipped the article's opening. Small rewrites of the already-spoken
    /// tail (markdown closing, reasoning scrubs) are not replacements and
    /// keep the offset, so nothing is repeated.
    ///
    /// - Returns: the offset into `current` to continue from.
    public static func resumeOffset(
        dispatched: String, current: String, rewriteSlack: Int = 24
    ) -> Int {
        guard !dispatched.isEmpty else { return 0 }
        var common = 0
        for (a, b) in zip(dispatched, current) {
            guard a == b else { break }
            common += 1
        }
        // Short spoken preambles get proportionally less slack, so a fully
        // replaced "Let me read that." is still recognized as replaced.
        let slack = min(rewriteSlack, dispatched.count / 4)
        if common >= dispatched.count - slack {
            return min(dispatched.count, current.count)
        }
        // Resume only at a word boundary of the shared opening: "Let me…"
        // replaced by "La Révolution…" shares one letter, not a word.
        let shared = Array(current.prefix(common))
        var boundary = common
        while boundary > 0, !shared[boundary - 1].isWhitespace { boundary -= 1 }
        return boundary
    }

    public static func takeSpeakablePrefix(
        _ text: String,
        generating: Bool,
        allowEarlyClause: Bool,
        minimumClause: Int = 56,
        maximumClause: Int = 112
    ) -> StreamingSpeechPrefix? {
        guard !text.isEmpty else { return nil }
        let chars = Array(text)
        let minimum = max(24, minimumClause)
        let maximum = max(minimum + 16, maximumClause)

        // A paragraph break is a semantic/prosody boundary, even when the
        // completed tail would otherwise fit in one backend window. In chat,
        // the deterministic "Want to hear about …?" offer is appended as a
        // new paragraph. Folding it into the answer's last Kokoro synthesis
        // window can smear the first word across the prior sentence. Consume
        // the two newlines but keep them out of the spoken prefix so the next
        // call begins cleanly at the next paragraph.
        if chars.count >= 2 {
            // A paragraph boundary must obey the backend cap too. Otherwise
            // a long paragraph bypasses all later sentence/clause bounds.
            let paragraphLimit = allowEarlyClause ? min(chars.count - 1, maximum + 1) : chars.count - 1
            for i in 0..<paragraphLimit
            where chars[i] == "\n" && chars[i + 1] == "\n" {
                let prefix = String(chars[0..<i])
                    .trimmingCharacters(in: .whitespacesAndNewlines)
                guard !prefix.isEmpty else { continue }
                return StreamingSpeechPrefix(
                    text: prefix,
                    consumedCharacters: i + 2,
                    boundary: .sentence)
            }
        }

        if !generating, !allowEarlyClause {
            return StreamingSpeechPrefix(
                text: text, consumedCharacters: text.count, boundary: .final)
        }

        // A completed short tail is already stable and should be spoken as-is.
        // Longer tails still need bounded draining for backends with small text
        // windows; otherwise their private chunkers create audible seams.
        if !generating,
           text.trimmingCharacters(in: .whitespacesAndNewlines).count <= maximum {
            return StreamingSpeechPrefix(
                text: text, consumedCharacters: text.count, boundary: .final)
        }

        // Use the first complete sentence, not the last one in the buffer:
        // smaller first synthesis work gets audio onto the player sooner. Do
        // not cross the requested backend cap even when the sentence is long.
        for i in chars.indices where ".!?".contains(chars[i]) {
            // During a stream, EOF is not proof of a boundary: "3." may be
            // followed by "14" in the next token. Wait for whitespace.
            guard i + 1 < chars.count, chars[i + 1].isWhitespace else { continue }
            if chars[i] == ".", isLikelyAbbreviation(chars, endingAt: i) {
                continue
            }
            let consumed = i + 1
            if consumed <= maximum {
                return StreamingSpeechPrefix(
                    text: String(chars[0..<consumed]),
                    consumedCharacters: consumed,
                    boundary: .sentence)
            }
            break
        }

        guard allowEarlyClause else { return nil }

        // Commas and semicolons give Kokoro a natural continuation cadence.
        // Require following whitespace so thousands separators and times do
        // not become false boundaries.
        if chars.count > minimum {
            let upperBound = min(chars.count, maximum)
            for i in minimum..<upperBound {
                let c = chars[i]
                let isClausePunctuation = c == "," || c == ";" || c == ":"
                    || c == "—" || c == "–" || c == ")" || c == "\n"
                guard isClausePunctuation else { continue }
                let followedByWhitespace = c == "\n"
                    || (i + 1 < chars.count && chars[i + 1].isWhitespace)
                guard followedByWhitespace else { continue }
                let consumed = i + 1
                return StreamingSpeechPrefix(
                    text: String(chars[0..<consumed]),
                    consumedCharacters: consumed,
                    boundary: .clause)
            }
        }

        // Do not wait indefinitely for punctuation in a very long sentence.
        // Snap to the last whitespace inside the cap; the caller can append
        // continuation punctuation for more natural prosody without changing
        // how many source characters were consumed.
        guard chars.count >= maximum else { return nil }
        // Once a forced wrap is necessary, prefer a shorter natural clause
        // over splitting a phrase at the far edge of the window. Do not cut
        // inside parenthetical dates; the closing parenthesis is a useful
        // boundary for a biographical lead. Keep exact source consumption.
        var parentheses = 0
        var earlierClause: Int?
        for i in 0..<min(minimum, chars.count) {
            let c = chars[i]
            if c == "(" { parentheses += 1 }
            if c == ")" { parentheses = max(0, parentheses - 1) }
            guard i >= 24, parentheses == 0,
                  ",;:—–)".contains(c),
                  i + 1 < chars.count, chars[i + 1].isWhitespace else { continue }
            earlierClause = i + 1
        }
        if let consumed = earlierClause {
            return StreamingSpeechPrefix(
                text: String(chars[0..<consumed]),
                consumedCharacters: consumed,
                boundary: .clause)
        }
        let cap = min(maximum, chars.count)
        var split: Int?
        if cap > minimum {
            for i in stride(from: cap - 1, through: minimum, by: -1)
            where chars[i].isWhitespace {
                split = i + 1
                break
            }
        }
        // A URL or another long token may contain no whitespace inside the
        // cap. A hard bound is still preferable to opaque backend chunking.
        let consumed = split ?? cap
        return StreamingSpeechPrefix(
            text: String(chars[0..<consumed]),
            consumedCharacters: consumed,
            boundary: .softWrap)
    }

    /// Whether it is safe to overlap TTS synthesis with model generation.
    /// A zero/negative available-memory value means the platform cannot
    /// provide the metric, so retain eager behavior rather than disabling it.
    public static func allowsEagerSynthesis(
        availableMemoryMB: Double,
        estimatedTTSMemoryMB: Int,
        minimumHeadroomMB: Double = 700
    ) -> Bool {
        guard availableMemoryMB > 0 else { return true }
        let required = max(
            minimumHeadroomMB,
            Double(max(0, estimatedTTSMemoryMB)) + 384)
        return availableMemoryMB >= required
    }

    /// Whether a selected neural voice is so expensive that the host should
    /// replace it with a lightweight system voice for safety. Thermal pressure
    /// alone must not replace small Core ML/ANE voices: Supertonic's measured
    /// peak is under 100 MB, while the crash-prone Kokoro + large-LLM overlap
    /// is measured in gigabytes. Keeping that distinction here prevents a
    /// merely `.serious` phone from silently discarding the user's voice.
    public static func requiresLightweightVoiceFallback(
        availableMemoryMB: Double,
        estimatedTTSMemoryMB: Int,
        minimumHeadroomMB: Double = 700,
        thermallyConstrained: Bool,
        highMemoryBackendThresholdMB: Int = 512
    ) -> Bool {
        guard estimatedTTSMemoryMB >= highMemoryBackendThresholdMB else {
            return false
        }
        if thermallyConstrained { return true }
        guard availableMemoryMB > 0 else { return false }
        return availableMemoryMB
            < Double(estimatedTTSMemoryMB) + minimumHeadroomMB
    }

    /// Avoid handing TTS tiny false sentences such as "Dr." or the first
    /// initial in "V. Putin". This intentionally favors a short allowlist and
    /// single-letter initials; ambiguous prose can wait for a clause boundary.
    private static func isLikelyAbbreviation(
        _ chars: [Character],
        endingAt periodIndex: Int
    ) -> Bool {
        var start = periodIndex
        while start > 0, !chars[start - 1].isWhitespace {
            start -= 1
        }
        // A markdown list marker ("1." at the start of a line) is not a
        // sentence: splitting there spoke "Options: 1." as one utterance
        // and left the marker on the wrong side of the chunk boundary.
        if start == 0 || chars[start - 1] == "\n",
           (2...3).contains(periodIndex - start + 1),
           chars[start..<periodIndex].allSatisfy({ $0.isASCII && $0.isNumber }) {
            return true
        }
        // "(c. 1500" / "(b. 1950": an opening bracket is not part of the word.
        while start < periodIndex, "([\"'“‘".contains(chars[start]) {
            start += 1
        }
        let token = String(chars[start...periodIndex]).lowercased()
        let common: Set<String> = [
            "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.",
            "st.", "vs.", "etc.", "e.g.", "i.e.", "u.s.", "u.k.",
            "a.m.", "p.m.",
            // Wikipedia date abbreviations. SpeechTextNormalizer expands
            // them ("circa", "B C"), so a chunk must not end on one.
            "ca.", "fl.", "approx.", "b.c.", "a.d.", "c.e.", "b.c.e.",
        ]
        if common.contains(token) { return true }
        return token.count == 2 && token.first?.isLetter == true
    }
}
