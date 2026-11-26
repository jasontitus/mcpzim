import Foundation

/// A small, deterministic answer contract. Retrieval synonyms are not proof
/// of a relationship: an authorship question needs a subject, an authorship
/// assertion and an identifiable work, not an incidental occurrence of 'write'.
public struct EvidenceQuestion: Equatable, Sendable {
    public enum Relation: String, Sendable { case authoredWorks, birthplace, causeOfDeath }
    public let relation: Relation
    public let workKind: String?
    private let permitsArticleSubject: Bool
    private var deathSubject: String? = nil

    public static func parse(_ question: String) -> EvidenceQuestion? {
        let q = question.lowercased()
        if let subject = causeOfDeathSubject(q) {
            return .init(relation: .causeOfDeath, workKind: nil,
                         permitsArticleSubject: true, deathSubject: subject)
        }
        if q.range(of: #"\bwhere\b"#, options: .regularExpression) != nil,
           q.range(of: #"\bborn\b"#, options: .regularExpression) != nil {
            let relativeOrMultiple = q.range(of: #"['’]s\b|\b(?:mother|father|parents|brother|sister|son|daughter|wife|husband|and|or)\b"#, options: .regularExpression) != nil
            return .init(relation: .birthplace, workKind: nil, permitsArticleSubject: !relativeOrMultiple)
        }
        guard q.range(of: #"^\s*(?:what|which)\b"#, options: .regularExpression) != nil,
              q.range(of: #"\b(?:write|wrote|written|author|authored|pen|penned)\b"#, options: .regularExpression) != nil else { return nil }
        let kinds = ["play", "book", "novel", "poem", "song", "essay", "story"]
        let words = Set(ArticleHeuristics.questionKeywords(q).map(ArticleHeuristics.stem))
        return .init(relation: .authoredWorks, workKind: kinds.first { words.contains($0) }, permitsArticleSubject: true)
    }

    private static func causeOfDeathSubject(_ question: String) -> String? {
        let patterns = [
            #"how\s+did\s+(.+?)\s+(?:die|pass away)"#,
            #"what\s+did\s+(.+?)\s+die\s+(?:of|from)"#,
            #"what\s+(?:was|is)\s+the\s+cause\s+of\s+death\s+(?:of|for)\s+(.+?)"#,
            #"what\s+(?:was|is)\s+(his|her|their|the)\s+cause\s+of\s+death"#,
            #"what\s+(?:was|is)\s+(.+?)['’]s\s+cause\s+of\s+death"#,
            #"what\s+caused\s+(.+?)(?:['’]s)?\s+death"#,
        ]
        for pattern in patterns {
            guard let regex = RegexCache.shared.compiled(
                #"^\s*(?:(?:and|so)\s+)?"# + pattern + #"[?.!\s]*$"#),
                let match = regex.firstMatch(in: question, range: NSRange(question.startIndex..., in: question)),
                let range = Range(match.range(at: 1), in: question) else { continue }
            return String(question[range])
        }
        return nil
    }

    private func acceptsDeathCause(sentence: String, preceding: [String], article: String,
                                   topic: String, section: String) -> Bool {
        guard let requested = deathSubject else { return false }
        let person = topic.replacingOccurrences(of: #"\s+\([^()]+\)$"#, with: "", options: .regularExpression)
        let surname = person.split(separator: " ").last.map(String.init) ?? person
        let contextualSubjects = ["he", "she", "they", "him", "his", "her", "them", "their", "the"]
        guard contextualSubjects.contains(requested) || [person, surname].contains(
            where: { EntityResolutionPolicy.sameTitle($0, requested) }) else { return false }

        let isBiography = EntityResolutionPolicy.sameTitle(article, topic)
        let names = (isBiography ? [person, surname] : [person])
            .map(NSRegularExpression.escapedPattern(for:))
        let namedActor = "(?:" + names.joined(separator: "|") + ")"
        // A first sentence under Death belongs to the biography subject.
        // Elsewhere require a named assertion, or a pronoun immediately
        // after a sentence that states the subject's death.
        let deathHeading = section.range(of: #"(?i)^(?:(?:illness|later years|final years) and )?death$"#,
                                         options: .regularExpression) != nil
        let followsNamedDeath = preceding.last?.range(
            of: "(?i)^" + namedActor
                + #"\s+(?:died|passed away)\b(?:(?!\b(?:and|but|while|when|whose)\b)[^;])*[.]$"#,
            options: .regularExpression) != nil
        let anchored = isBiography && ((preceding.isEmpty && deathHeading) || followsNamedDeath)
        let actor = anchored ? "(?:" + namedActor + "|he|she|they)" : namedActor
        let possessive = anchored ? "(?:" + namedActor + "['’]s|his|her|their)" : namedActor + "['’]s"
        let date = #"(?:\s+on\s+(?:\p{L}+\s+\d{1,2},?\s+\d{3,4}|\d{1,2}\s+\p{L}+\s+\d{3,4}))?,?"#
        let assertion = #"(?:(?:died|passed away)"# + date
            + #"\s+(?:of|from|due to|as a result of)|succumbed to|was killed by)"#
        let causalPhrase = "(?i)^(?:" + actor + #"\s+"# + assertion
            + "|" + possessive + #"\s+death\s+(?:was caused by|resulted from)|the cause of\s+"#
            + possessive + #"\s+death\s+was)\s+"#
        return sentence.range(of: causalPhrase + #"(?!(?:unknown|undetermined|unspecified)\b)\S"#,
                              options: .regularExpression) != nil
    }

    public static func lemma(_ word: String) -> String {
        switch word.lowercased() {
        case "write", "writes", "wrote", "written", "writing": return "write"
        case "authored", "authoring", "authors": return "author"
        case "penned", "penning": return "pen"
        default: return word
        }
    }

    /// Conservative English patterns. Unsupported syntax falls back to more
    /// evidence, never to model knowledge. Quotes and other people's actions
    /// cannot borrow the article subject merely by occurring in its article.
    func accepts(sentence: String, preceding: [String], article: String,
                 topic: String, section: String) -> Bool {
        if relation == .causeOfDeath {
            return acceptsDeathCause(sentence: sentence, preceding: preceding, article: article,
                                     topic: topic, section: section)
        }
        let names = [topic, topic.split(separator: " ").last.map(String.init) ?? topic]
            .map(NSRegularExpression.escapedPattern(for:))
        let subject = "(?:" + names.joined(separator: "|") + ")"
        func matches(_ text: String, _ pattern: String) -> Bool {
            text.range(of: pattern, options: .regularExpression) != nil
        }
        if relation == .birthplace {
            guard permitsArticleSubject, EntityResolutionPolicy.sameTitle(article, topic) else { return false }
            // Keep the full title for source identity, but remove a trailing
            // disambiguator when matching the person's name in source prose.
            let person = topic.replacingOccurrences(of: #"\s+\([^()]+\)$"#, with: "", options: .regularExpression)
            let birthNames = [person, person.split(separator: " ").last.map(String.init) ?? person]
                .map(NSRegularExpression.escapedPattern(for:))
            let birthActor = "(?:" + birthNames.joined(separator: "|") + ")"
            // Require a named assertion: even a preceding subject sentence
            // can introduce another person whose pronoun follows it.
            guard let assertion = sentence.range(of: "(?i)^" + birthActor + #"\s+(?:was|is)\s+born\b"#,
                                                  options: .regularExpression) else { return false }
            let remainder = String(sentence[assertion.upperBound...])
            let placePattern = #"(?i:\b(?:in|at)\s+(?:the\s+)?)(?!(?i:January|February|March|April|May|June|July|August|September|October|November|December)\b)\p{Lu}[\p{L}’'-]+"#
            guard let place = remainder.range(of: placePattern, options: .regularExpression) else { return false }
            let between = String(remainder[..<place.lowerBound])
            return !matches(between, #"(?i)[;.!?]|\b(?:and|but|whose|mother|father|parents|wife|husband|brother|sister|son|daughter)\b"#)
        }
        // Pronouns are accepted only in an unbroken subject-anchored run.
        // A new named subject, quotation or unrecognized sentence breaks it.
        var anchored = false
        if EntityResolutionPolicy.sameTitle(article, topic) {
            for prior in preceding {
                if matches(prior, "(?i)^" + subject + #"\s*(?:\(|was\b|is\b|was born\b)"#) { anchored = true }
                else if !matches(prior, #"(?i)^(?:he|she|his|her)\b"#) { anchored = false }
            }
        }
        let actor = anchored ? "(?:" + subject + "|[Hh]e|[Ss]he)" : subject
        let possessive = anchored ? "(?:" + subject + "['’]s|[Hh]is|[Hh]er)" : subject + "['’]s"
        let verbs = #"(?:wrote|writes|has written|had written|authored|penned)"#
        let assertion = "(?i)^" + actor + #"\s+"# + verbs + #"\s+"#
        let list = "(?i)^" + possessive + #"\s+(?:plays|books|novels|poems|songs|essays|stories|works)\s+(?:include|included|are|were)\s+"#
        guard let range = sentence.range(of: assertion, options: .regularExpression)
                ?? sentence.range(of: list, options: .regularExpression) else { return false }
        let object = String(sentence[range.upperBound...])
        // Don't treat hypothetical/negative actions as authored works.
        guard !matches(object, #"(?i)^(?:no|not|nothing|that|about|to|for|prolifically|frequently)\b"#),
              !matches(object, #"(?i)\b(?:would|might|could|if)\b"#) else { return false }
        // An object must contain a named work. This also rejects 'many plays'
        // and 'until his death' as answers to 'what did he write?'.
        guard matches(object, #"(?:^|\s|[“\"])[A-Z][\p{L}’'-]{2,}"#) else { return false }
        if let workKind {
            let words = Set(ArticleHeuristics.questionKeywords(sentence + " " + section).map(ArticleHeuristics.stem))
            guard words.contains(workKind) else { return false }
            let explicitKinds = ["play", "book", "novel", "poem", "song", "essay", "story"]
            let objectWords = Set(ArticleHeuristics.questionKeywords(object).map(ArticleHeuristics.stem))
            if explicitKinds.contains(where: { $0 != workKind && objectWords.contains($0) }),
               !objectWords.contains(workKind) { return false }
        }
        return true
    }
}

/// Only spelling presentation differences authorize an automatic title-index
/// match. Real redirect paths are resolved separately by the ZIM reader.
public enum EntityResolutionPolicy {
    public static func sameTitle(_ a: String, _ b: String) -> Bool {
        func normalized(_ s: String) -> String {
            s.replacingOccurrences(of: "_", with: " ")
                .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
                .trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }
        return normalized(a) == normalized(b)
    }
}
