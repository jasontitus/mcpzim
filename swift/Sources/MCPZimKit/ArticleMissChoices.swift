// SPDX-License-Identifier: MIT
import Foundation

/// The titles an `article_overview` miss offers ("Did you mean …?") become
/// real suggestion cards, so a tap or a spoken reply — even a re-misheard
/// one — opens the offered article instead of starting a model search.
public enum ArticleMissChoices {
    /// Cards for every offered title, in offer order. Rows carrying the
    /// archive path/zim keep that identity; bare titles fall back to a plain
    /// "Tell me about …" prompt. Mirrors the six titles the reply can name.
    public static func threads(fromMissResult result: [String: Any]) -> [DiscoveryThread] {
        let rows = (result["disambiguation"] as? [[String: String]]) ?? []
        var seen = Set<String>()
        var threads: [DiscoveryThread] = []
        for row in rows {
            guard let title = row["title"], !title.isEmpty, seen.insert(title).inserted else { continue }
            threads.append(DiscoveryThread(label: title, kind: .topic, source: .wikilink,
                zimPath: row["path"], zim: row["zim"], prompt: "Tell me about \(title)"))
        }
        for title in (result["suggestions"] as? [String]) ?? [] where !title.isEmpty {
            guard seen.insert(title).inserted else { continue }
            threads.append(DiscoveryThread(label: title, kind: .topic, source: .wikilink,
                prompt: "Tell me about \(title)"))
        }
        return Array(threads.prefix(6))
    }
}

/// Phrases handed to the speech recognizer as `contextualStrings` so names
/// the conversation is about (offered titles, the article under discussion)
/// win over common-word guesses ("Duchy" heard as "Dutch").
public enum SpeechRecognitionHints {
    /// Apple recommends keeping contextual strings short and few.
    public static let maxPhrases = 40
    public static let maxPhraseLength = 64

    public static func phrases(_ candidates: [String]) -> [String] {
        let generic: Set<String> = ["read full article", "another topic", "more topics"]
        var seen = Set<String>()
        var out: [String] = []
        // Question-shaped cards ("How was it first detected?") are prompts,
        // not names; they would bias the recognizer toward whole sentences.
        for raw in candidates where !raw.contains("?") {
            var phrase = raw
            // "Mercury (planet)" is spoken as "Mercury".
            if let paren = phrase.range(of: " (") { phrase = String(phrase[..<paren.lowerBound]) }
            phrase = phrase.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
            let key = phrase.lowercased()
            guard !phrase.isEmpty, phrase.count <= maxPhraseLength,
                  !generic.contains(key),
                  seen.insert(key).inserted else { continue }
            out.append(phrase)
            if out.count == maxPhrases { break }
        }
        return out
    }
}
