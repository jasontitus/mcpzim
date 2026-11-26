// SPDX-License-Identifier: MIT
//
// Text → speakable text, shared by every TTS engine.
//
// The engines read text very differently, so the normalizer is a stack of
// small pure layers selected by an engine profile:
//
//   • Kokoro (MisakiSwift G2P). Misaki already expands digits, years
//     (every bare 4-digit number), `$`/`£`/`€` amounts and `%`. It spells an
//     all-caps out-of-vocabulary token letter by letter ("VIII" → "V I I I"),
//     reads an en-dash range as a pause with no "to", has "AD" in its lexicon
//     as the noun "ad", and silently drops tokens it cannot phonemize (`°`,
//     `²`, `±`, `≈`, `×`). It also honours inline `[word](/IPA/)` overrides,
//     which must survive normalization untouched.
//   • Supertonic 3 (FluidAudio). A character-level model with no G2P: it sees
//     raw characters after FluidAudio's NFKD + punctuation cleanup (which
//     maps `²` to a plain `2`, `[ ] | / #` to spaces, and nothing else).
//   • System (AVSpeechSynthesizer). Apple's front end does its own number,
//     date and abbreviation reading in the voice's own language. It is also
//     the voice used for non-English archives, so it only receives the
//     language-neutral cleanup layer (markdown, links, citation markers).
//
// Digits for Supertonic: we deliberately do NOT spell numbers as words.
// Supertonic's upstream release is trained on raw text including numbers,
// dates and currency, and a hand-rolled number-to-words pass would have to
// reproduce year/ordinal/currency/decimal reading rules exactly (and get
// them wrong in new ways). Every Supertonic layer here only rewrites
// symbols, abbreviations and context that a character model cannot infer
// (`VIII` after a monarch's name, `km²`, `BC`, `c.`, a range dash) into
// plain words while leaving the digits themselves alone.
//
// The normalizer runs per streamed chunk (inside each engine's `speakChunk`),
// not over the whole growing reply: rewriting the whole reply would make the
// normalized prefix unstable while tokens are still arriving, which breaks
// the controller's character-offset bookkeeping. Every layer is therefore
// local (line-, token- or pair-scoped) and tolerant of a chunk that starts
// or ends mid-construct.

import Foundation

public enum SpeechTextNormalizer {

    public enum Profile: Sendable, Equatable {
        /// Kokoro + MisakiSwift G2P (English only).
        case kokoro
        /// Supertonic 3 character model (English only).
        case supertonic
        /// AVSpeechSynthesizer, any language: markdown/link cleanup only.
        case system
    }

    /// Normalize one chunk of text for `profile`.
    public static func normalize(_ text: String, for profile: Profile) -> String {
        var protected = ProtectedSpans()
        var t = protected.protectMisakiOverrides(text)

        t = stripMarkdown(t, profile: profile)
        if profile != .system {
            t = expandRouteNotes(t)
            t = expandCurrencyMagnitudes(t)
            t = expandCircaAndLifeAbbreviations(t)
            t = expandEras(t)
            t = expandRomanNumerals(t)
            // Units before ranges so "5–10km" becomes "5–10 kilometres"
            // and then "5 to 10 kilometres".
            t = expandUnitsAndSymbols(t)
            t = expandRanges(t)
            t = expandRouteAbbreviations(t)
        }
        if profile == .kokoro {
            t = applyKokoroG2PWorkarounds(t)
        }
        t = tidyWhitespace(t)
        // Misaki consumes `[word](/IPA/)` itself; other engines would read
        // the IPA as characters, so they get the plain word.
        return protected.restore(t, keepOverrides: profile == .kokoro)
    }

    // MARK: - Misaki override protection

    /// Misaki's inline pronunciation override syntax is `[word](/IPA/)`,
    /// `[word](#…#)`, or a stress number `[word](-1)` / `[word](+0.5)`.
    /// Without protection, the markdown-link layer would flatten it to
    /// `word` and the Kokoro paren layer used to turn `(` into `, `.
    struct ProtectedSpans {
        private var spans: [(grapheme: String, original: String)] = []
        private static let open: Character = "\u{E000}"
        private static let close: Character = "\u{E001}"
        private static let indexBase: UInt32 = 0xE100

        mutating func protectMisakiOverrides(_ text: String) -> String {
            let pattern = #"\[([^\[\]\n]+)\]\((/[^/()\n]+/|#[^#()\n]+#|[+-]?\d+(?:\.\d+)?)\)"#
            return SpeechTextNormalizer.replace(text, pattern) { match, ns in
                let grapheme = ns.substring(with: match.range(at: 1))
                let original = ns.substring(with: match.range)
                spans.append((grapheme, original))
                let index = Character(Unicode.Scalar(Self.indexBase + UInt32(spans.count - 1))!)
                return String([Self.open, index, Self.close])
            }
        }

        func restore(_ text: String, keepOverrides: Bool) -> String {
            guard !spans.isEmpty else { return text }
            var out = text
            for (i, span) in spans.enumerated() {
                let index = Character(Unicode.Scalar(Self.indexBase + UInt32(i))!)
                out = out.replacingOccurrences(
                    of: String([Self.open, index, Self.close]),
                    with: keepOverrides ? span.original : span.grapheme)
            }
            return out
        }
    }

    // MARK: - Layer 1: markdown, links, citation markers (every profile)

    static func stripMarkdown(_ input: String, profile: Profile) -> String {
        var t = input
        // Code fences: drop the fence line, keep any code text between.
        t = replace(t, #"(?m)^[ \t]{0,3}(?:```|~~~)[^\n]*$\n?"#, "")
        // Table separator rows and horizontal rules carry no words.
        t = replace(t, #"(?m)^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(?:\|[ \t]*:?-{3,}:?[ \t]*)*\|?[ \t]*$\n?"#, "")
        t = replace(t, #"(?m)^[ \t]*(?:[-*_][ \t]*){3,}$\n?"#, "")
        // Table rows: read cells as a comma-separated list.
        t = replace(t, #"(?m)^[ \t]*\|(.*)\|[ \t]*$"#) { m, ns in
            ns.substring(with: m.range(at: 1))
                .split(separator: "|")
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
                .joined(separator: ", ")
        }
        // Headings become a short sentence so the voice pauses after them.
        t = replace(t, #"(?m)^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t#]*$"#) { m, ns in
            let heading = ns.substring(with: m.range(at: 1))
            guard let last = heading.last, !".!?:;".contains(last) else { return heading }
            return heading + "."
        }
        // Block quotes and list markers at the start of a line (or chunk).
        t = replace(t, #"(?m)^[ \t]{0,3}>[ \t]?"#, "")
        t = replace(t, #"(?m)^[ \t]*[-*+•][ \t]+"#, "")
        // `1.` / `2)` list markers: one or two digits only, so a year such as
        // "1945. The war…" at a line start is never removed. Only after a
        // real newline: this runs once per streamed chunk, and a chunk that
        // begins mid-sentence with "11. It landed…" (after "…was Apollo")
        // is a number, not a marker.
        t = replace(t, #"(?<=\n)[ \t]*\d{1,2}[.)][ \t]+(?=\S)"#, "")
        // Images keep their alt text; links keep their visible text.
        t = replace(t, #"!\[([^\]\n]*)\]\([^)\n]*\)"#, "$1")
        t = replace(t, #"\[([^\[\]\n]+)\]\([^)\s]+(?:[ \t]+"[^"\n]*")?\)"#, "$1")
        // Autolinks and bare URLs: speak the host the way a person would
        // ("nasa dot gov") instead of "h t t p s colon slash slash…". Dropping
        // the URL silently leaves "see  for details"; a host is short and
        // still tells the listener where the link points. The System voice
        // gets the bare host because AVSpeech reads hosts in its own language.
        t = replace(t, #"<((?:https?|ftp)://[^>\s]+)>"#, "$1")
        t = replace(t, #"(?i)\b(?:(?:https?|ftp)://|www\.)[^\s<>()\[\]{}"]+"#) { m, ns in
            spokenURL(ns.substring(with: m.range), profile: profile)
        }
        // Emphasis. Paired markers first, then any marker orphaned by a chunk
        // split; `*` between digits ("5 * 3") is multiplication and stays.
        t = replace(t, #"\*\*(?=\S)(.+?)(?<=\S)\*\*"#, "$1")
        t = replace(t, #"(?<![\p{L}\p{N}_])__(?=\S)(.+?)(?<=\S)__(?![\p{L}\p{N}_])"#, "$1")
        t = replace(t, #"(?<![\p{L}\p{N}*])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![\p{L}\p{N}*])"#, "$1")
        t = replace(t, #"(?<![\p{L}\p{N}_])_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?![\p{L}\p{N}_])"#, "$1")
        t = replace(t, #"(?<!\d[ \t]?)\*+(?![ \t]?\d)"#, "")
        t = t.replacingOccurrences(of: "__", with: "")
        t = t.replacingOccurrences(of: "`", with: "")
        t = replace(t, #"(?i)<br\s*/?>"#, " ")
        // Bracketed citation markers ("[12]", "[citation needed]").
        t = replace(t, #"\[\s*\d{1,3}\s*\]"#, "")
        t = replace(t, #"(?i)\[\s*(?:citation needed|note \d+|nb \d+|[a-z])\s*\]"#, "")
        return t
    }

    private static func spokenURL(_ raw: String, profile: Profile) -> String {
        var url = raw
        var trailing = ""
        while let last = url.last, ".,;:!?'".contains(last) {
            trailing = String(last) + trailing
            url.removeLast()
        }
        var host = url
        if let scheme = host.range(of: "://") { host = String(host[scheme.upperBound...]) }
        if let slash = host.firstIndex(where: { "/?#".contains($0) }) { host = String(host[..<slash]) }
        if let at = host.lastIndex(of: "@") { host = String(host[host.index(after: at)...]) }
        if let colon = host.firstIndex(of: ":") { host = String(host[..<colon]) }
        if host.lowercased().hasPrefix("www.") { host = String(host.dropFirst(4)) }
        guard !host.isEmpty else { return trailing }
        let spoken = profile == .system
            ? host
            : host.split(separator: ".").joined(separator: " dot ")
        return spoken + trailing
    }

    // MARK: - Layer 2: route phrases

    static func expandRouteNotes(_ input: String) -> String {
        var t = input.replacingOccurrences(of: "(unnamed road)", with: "an unnamed road")
        t = t.replacingOccurrences(of: "(unnamed)", with: "an unnamed road")
        return t
    }

    // MARK: - Layer 3: currency with a magnitude word

    /// "$500 million" must be read "five hundred million dollars", not
    /// "five hundred dollars million" (ported from kiwix-tauri
    /// `normalize_currency`, extended to £/€, `k`, and `US$`-style prefixes).
    /// A plain amount ("$2,000", "$2.50") is left for the engine: Misaki
    /// already reads it correctly, including cents.
    static func expandCurrencyMagnitudes(_ input: String) -> String {
        let pattern = #"(?i)(?<![\p{L}\p{N}])(US|A|C|NZ|HK|S)?([$£€])\s*([0-9][0-9,]*(?:\.[0-9]+)?)\s*(thousand|million|billion|trillion|bn|tn|m|k)\b"#
        return replace(input, pattern) { m, ns in
            let prefix = m.range(at: 1).location == NSNotFound
                ? "" : ns.substring(with: m.range(at: 1)).uppercased()
            let symbol = ns.substring(with: m.range(at: 2))
            let amount = ns.substring(with: m.range(at: 3))
            let magnitude: String
            switch ns.substring(with: m.range(at: 4)).lowercased() {
            case "m": magnitude = "million"
            case "bn": magnitude = "billion"
            case "tn": magnitude = "trillion"
            case "k": magnitude = "thousand"
            case let word: magnitude = word
            }
            let currency: String
            switch symbol {
            case "£": currency = "pounds"
            case "€": currency = "euros"
            default:
                switch prefix {
                case "US": currency = "U.S. dollars"
                case "A": currency = "Australian dollars"
                case "C": currency = "Canadian dollars"
                case "NZ": currency = "New Zealand dollars"
                case "HK": currency = "Hong Kong dollars"
                case "S": currency = "Singapore dollars"
                default: currency = "dollars"
                }
            }
            return "\(amount) \(magnitude) \(currency)"
        }
    }

    // MARK: - Layer 4: circa and biographical abbreviations

    /// "c. 1500", "ca. 1500", "c.1500" → "circa 1500"; "fl. 1200" →
    /// "flourished 1200"; "b. 1950" / "d. 1820" / "r. 1509" → born / died /
    /// reigned. Every form requires a digit next, and a non-word, non-period
    /// character before, so "D.C. 1990", "a.k.a.", "etc." and initials are
    /// untouched.
    static func expandCircaAndLifeAbbreviations(_ input: String) -> String {
        var t = input
        let rules: [(String, String)] = [
            // Lowercase only: "Vitamin C. 1500 mg" must not become "circa".
            (#"(?<![\p{L}\p{N}.])(?:c|ca|circ)\.[ \t]?(?=\d)"#, "circa "),
            (#"(?<![\p{L}\p{N}.])fl\.[ \t]?(?=\d)"#, "flourished "),
            (#"(?<![\p{L}\p{N}.])b\.[ \t]?(?=\d)"#, "born "),
            (#"(?<![\p{L}\p{N}.])d\.[ \t]?(?=\d)"#, "died "),
            (#"(?<![\p{L}\p{N}.])r\.[ \t]?(?=\d)"#, "reigned "),
        ]
        for (pattern, template) in rules { t = replace(t, pattern, template) }
        return t
    }

    // MARK: - Layer 5: eras

    /// "500 BC" → "500 B C"; "AD 79" / "79 AD" → "A D 79" / "79 A D";
    /// "BCE" / "CE" likewise. Only adjacent to a number: the noun "ad", the
    /// word "AD" elsewhere and "CE" marks on products are untouched.
    static func expandEras(_ input: String) -> String {
        // Dotted forms. A sentence-final "B.C." keeps one period so the
        // voice still ends the sentence; mid-sentence the periods go.
        var t = replace(
            input,
            #"(\d)[ \t]*(B\.[ \t]?C\.[ \t]?E\.|B\.[ \t]?C\.|A\.[ \t]?D\.|C\.[ \t]?E\.)(?![\p{L}\p{N}])"#
        ) { m, ns in
            let digit = ns.substring(with: m.range(at: 1))
            let letters = ns.substring(with: m.range(at: 2))
                .filter { $0.isLetter }.map(String.init).joined(separator: " ")
            let after = ns.substring(from: m.range.location + m.range.length)
            let endsSentence = after.trimmingCharacters(in: .whitespaces).isEmpty
                || after.range(of: #"^[ \t]+\p{Lu}"#, options: .regularExpression) != nil
            return "\(digit) \(letters)" + (endsSentence ? "." : "")
        }
        let rules: [(String, String)] = [
            (#"(?<![\p{L}\p{N}.])A\.[ \t]?D\.[ \t]*(?=\d)"#, "A D "),
            (#"(\d)[ \t]*BCE\b"#, "$1 B C E"),
            (#"(\d)[ \t]*BC\b"#, "$1 B C"),
            (#"(\d)[ \t]*CE\b"#, "$1 C E"),
            (#"(\d)[ \t]*AD\b"#, "$1 A D"),
            (#"\bAD[ \t]+(?=\d)"#, "A D "),
        ]
        for (pattern, template) in rules { t = replace(t, pattern, template) }
        return t
    }

    // MARK: - Layer 6: Roman numerals

    /// Monarchs, popes and other regnal names. A numeral after one of these
    /// is an ordinal ("Henry VIII" → "Henry the Eighth"). This list is the
    /// only context in which a single-letter numeral (`I`, `V`, `X`) is read
    /// as an ordinal, which keeps the pronoun "I" and initials ("V. S.
    /// Naipaul") safe.
    static let regnalNames: Set<String> = [
        "Abdullah", "Adrian", "Afonso", "Albert", "Alexander", "Alexios", "Alfonso",
        "Amadeus", "Amenhotep", "Anastasius", "Andrew", "Andronikos", "Anne", "Antiochus",
        "Artaxerxes", "Baldwin", "Basil", "Benedict", "Boleslaus", "Boniface", "Boris",
        "Carl", "Carlos", "Carol", "Casimir", "Catherine", "Celestine", "Charles",
        "Christian", "Clement", "Constantine", "Cyrus", "Darius", "David", "Duncan",
        "Edmund", "Edward", "Elizabeth", "Eric", "Erik", "Ethelred", "Eugene", "Faisal",
        "Felipe", "Felix", "Ferdinand", "Fernando", "Francis", "Franz", "Frederick",
        "Frederik", "Friedrich", "Fuad", "George", "Gregory", "Gustaf", "Gustav",
        "Gustavus", "Haakon", "Harald", "Henri", "Henry", "Honorius", "Hugh", "Hussein",
        "Innocent", "Isaac", "Isabella", "Ivan", "Jacob", "James", "Jean", "Joao", "John",
        "Joseph", "Juan", "Julius", "Justinian", "Kamehameha", "Karl", "Kenneth",
        "Ladislaus", "Leo", "Leopold", "Louis", "Ludwig", "Magnus", "Mahmud", "Malcolm",
        "Manuel", "Margaret", "Maria", "Martin", "Mary", "Matthias", "Maximilian", "Mehmed",
        "Michael", "Murad", "Napoleon", "Nicholas", "Olaf", "Olav", "Oscar", "Otto",
        "Paul", "Pedro", "Peter", "Philip", "Philippe", "Pius", "Ptolemy", "Rama",
        "Ramesses", "Rameses", "Richard", "Robert", "Rudolf", "Sancho", "Selim",
        "Seleucus", "Sergius", "Sigismund", "Sixtus", "Stephen", "Suleiman", "Theodore",
        "Theodosius", "Thutmose", "Umberto", "Urban", "Valdemar", "Victor", "Vladislaus",
        "Wilhelm", "Willem", "William", "Xerxes",
    ]

    /// Words after which a numeral is a cardinal ("Type II diabetes" →
    /// "Type Two diabetes", "Super Bowl LV" → "Super Bowl Fifty-Five").
    /// Single-letter numerals are accepted here too ("Part V", "Saturn V").
    static let cardinalContexts: Set<String> = [
        "Act", "Annex", "Apollo", "Appendix", "Article", "Book", "Bowl", "Canto",
        "Category", "Chapter", "Class", "Council", "Division", "Episode", "Gemini",
        "Grade", "Group", "Level", "Mark", "Mk", "Part", "Phase", "Psalm", "Region",
        "Rocky", "Saturn", "Schedule", "Section", "Series", "Stage", "Title", "Tier",
        "Type", "Vatican", "Vol", "Volume", "War", "Wave", "Zone",
    ]

    /// Capitalised function words that commonly precede an acronym which
    /// happens to be a valid numeral ("An IV drip", "The XI").
    static let numeralStopWords: Set<String> = [
        "A", "An", "And", "As", "At", "But", "By", "For", "From", "Her", "His", "If",
        "In", "Its", "My", "No", "Of", "On", "Or", "Our", "So", "That", "The", "Their",
        "These", "This", "Those", "To", "With", "Your",
    ]

    /// Roman numerals → words, in name context only.
    ///
    /// Heuristic, in order:
    ///  1. Only the letters I, V, X and L are considered. C, D and M are
    ///     excluded outright, which keeps "DC", "MD", "LCD", "CV", "MI",
    ///     "MIX" and "CIVIL" untouched; real regnal and sequel numbers stay
    ///     below 90 (Louis XVIII, Pope Leo XIV, Super Bowl LVIII).
    ///  2. The token must be a well-formed numeral directly after a
    ///     Capitalised word on the same line.
    ///  3. After a regnal name (above) → ordinal: "Henry VIII" → "Henry the
    ///     Eighth", "Pope John Paul II" → "John Paul the Second".
    ///  4. After a cardinal-context word → cardinal: "Type II", "Part IV".
    ///  5. After any other Capitalised word, only numerals of two or more
    ///     letters → cardinal ("Final Fantasy VII" → "Final Fantasy Seven",
    ///     "Thutmose Three" for an unlisted pharaoh is still intelligible,
    ///     whereas the old letter-by-letter reading was not). Single letters
    ///     are never read in this fallback, so "Then I went" is safe.
    ///  6. "Malcolm X" and the clothing size "XL" are explicit exceptions.
    static func expandRomanNumerals(_ input: String) -> String {
        var t = replace(input, #"\bWorld War I\b(?!['’]?\p{L})"#, "World War One")
        t = replace(t, #"\bWorld War II\b"#, "World War Two")
        let pattern = #"\b(\p{Lu}\p{Ll}+)([ \t]+)([IVXL]{1,7})\b(?![-–]?\d)(?!\.\p{Lu})"#
        return replace(t, pattern) { m, ns in
            let word = ns.substring(with: m.range(at: 1))
            let space = ns.substring(with: m.range(at: 2))
            let numeral = ns.substring(with: m.range(at: 3))
            guard !numeralStopWords.contains(word),
                  !(word == "Malcolm" && numeral == "X"),
                  numeral != "XL",
                  let value = romanValue(numeral)
            else { return nil }
            let spoken: String
            if regnalNames.contains(word) {
                spoken = "the " + ordinalWords(value)
            } else if cardinalContexts.contains(word) {
                spoken = cardinalWords(value)
            } else if numeral.count >= 2 {
                spoken = cardinalWords(value)
            } else {
                return nil
            }
            return word + space + spoken
        }
    }

    /// Strict parse of I/V/X/L numerals (1…89). Returns nil for malformed
    /// sequences such as "IIII", "VV", "IL" or "XXL".
    static func romanValue(_ s: String) -> Int? {
        guard !s.isEmpty,
              s.range(of: #"^(XL|L?X{0,3})(IX|IV|V?I{0,3})$"#, options: .regularExpression) != nil
        else { return nil }
        let values: [Character: Int] = ["I": 1, "V": 5, "X": 10, "L": 50]
        var total = 0
        let chars = Array(s)
        for (i, c) in chars.enumerated() {
            let v = values[c]!
            if i + 1 < chars.count, let next = values[chars[i + 1]], next > v {
                total -= v
            } else {
                total += v
            }
        }
        return total > 0 ? total : nil
    }

    private static let unitWords = [
        "", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine",
        "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen",
        "Seventeen", "Eighteen", "Nineteen",
    ]
    private static let unitOrdinals = [
        "", "First", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth",
        "Ninth", "Tenth", "Eleventh", "Twelfth", "Thirteenth", "Fourteenth", "Fifteenth",
        "Sixteenth", "Seventeenth", "Eighteenth", "Nineteenth",
    ]
    private static let tensWords = [
        "", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety",
    ]
    private static let tensOrdinals = [
        "", "", "Twentieth", "Thirtieth", "Fortieth", "Fiftieth", "Sixtieth", "Seventieth",
        "Eightieth", "Ninetieth",
    ]

    static func cardinalWords(_ n: Int) -> String {
        guard n > 0, n < 100 else { return String(n) }
        if n < 20 { return unitWords[n] }
        let tens = tensWords[n / 10]
        return n % 10 == 0 ? tens : tens + "-" + unitWords[n % 10]
    }

    static func ordinalWords(_ n: Int) -> String {
        guard n > 0, n < 100 else { return String(n) }
        if n < 20 { return unitOrdinals[n] }
        return n % 10 == 0
            ? tensOrdinals[n / 10]
            : tensWords[n / 10] + "-" + unitOrdinals[n % 10]
    }

    // MARK: - Layer 7: numeric ranges

    /// Insert "to" into numeric ranges; the digits stay digits so Misaki
    /// keeps its year reading ("1914–1918" → "1914 to 1918" → "nineteen
    /// fourteen to nineteen eighteen").
    ///
    ///  • En dash: any two numbers ("pages 10–20", "(1769–1821)"). Wikipedia
    ///    also uses the en dash for scores; "won 3–2" → "won 3 to 2" is how a
    ///    score is spoken, so no exception is needed.
    ///  • Hyphen: only a 4-digit year followed by a 2- or 4-digit year that
    ///    is later ("1914-18", "2024-2025"). Phone numbers ("555-1234"),
    ///    ISO dates ("2024-05-01"), ISBNs and "1998-02" are untouched.
    static func expandRanges(_ input: String) -> String {
        var t = replace(
            input,
            #"(?<![\p{L}\p{N}.,:/–-])(\d{1,4}(?:,\d{3})*(?:\.\d+)?)[ \t]*–[ \t]*(\d{1,4}(?:,\d{3})*(?:\.\d+)?)(?![\p{L}\p{N}–-]|[.,:/]\d)"#,
            "$1 to $2")
        t = replace(t, #"(?<![\p{L}\p{N}.,:/–-])(\d{4})-(\d{4}|\d{2})(?![\p{L}\p{N}–-]|[.,:/]\d)"#) { m, ns in
            let first = ns.substring(with: m.range(at: 1))
            let second = ns.substring(with: m.range(at: 2))
            guard let a = Int(first), let b = Int(second) else { return nil }
            let later = second.count == 4 ? b > a : b > a % 100
            return later ? "\(first) to \(second)" : nil
        }
        return t
    }

    // MARK: - Layer 8: units and symbols

    private struct Unit {
        let pattern: String
        let singular: String
        let plural: String
    }

    /// Compound and area units first so "km/h" and "km²" are not split by
    /// the plain "km" rule. Matching is case-sensitive ("M" is never metres)
    /// and requires a number immediately before.
    private static let units: [Unit] = [
        Unit(pattern: "km/h|kph|km/hr", singular: "kilometre per hour", plural: "kilometres per hour"),
        Unit(pattern: "mph", singular: "mile per hour", plural: "miles per hour"),
        Unit(pattern: "m/s", singular: "metre per second", plural: "metres per second"),
        Unit(pattern: "km²|km\\^2|sq km|sq\\. km", singular: "square kilometre", plural: "square kilometres"),
        Unit(pattern: "mi²|mi\\^2|sq mi|sq\\. mi", singular: "square mile", plural: "square miles"),
        Unit(pattern: "ft²|sq ft|sq\\. ft", singular: "square foot", plural: "square feet"),
        Unit(pattern: "m²|m\\^2", singular: "square metre", plural: "square metres"),
        Unit(pattern: "m³|m\\^3", singular: "cubic metre", plural: "cubic metres"),
        Unit(pattern: "km", singular: "kilometre", plural: "kilometres"),
        Unit(pattern: "cm", singular: "centimetre", plural: "centimetres"),
        Unit(pattern: "mm", singular: "millimetre", plural: "millimetres"),
        Unit(pattern: "mi", singular: "mile", plural: "miles"),
        Unit(pattern: "ft", singular: "foot", plural: "feet"),
        Unit(pattern: "kg", singular: "kilogram", plural: "kilograms"),
        Unit(pattern: "lbs?", singular: "pound", plural: "pounds"),
        Unit(pattern: "GHz", singular: "gigahertz", plural: "gigahertz"),
        Unit(pattern: "MHz", singular: "megahertz", plural: "megahertz"),
        Unit(pattern: "kHz", singular: "kilohertz", plural: "kilohertz"),
        Unit(pattern: "Hz", singular: "hertz", plural: "hertz"),
        Unit(pattern: "GW", singular: "gigawatt", plural: "gigawatts"),
        Unit(pattern: "MW", singular: "megawatt", plural: "megawatts"),
        Unit(pattern: "kW", singular: "kilowatt", plural: "kilowatts"),
        Unit(pattern: "min", singular: "minute", plural: "minutes"),
        Unit(pattern: "hrs?|h", singular: "hour", plural: "hours"),
        Unit(pattern: "m", singular: "metre", plural: "metres"),
    ]

    static func expandUnitsAndSymbols(_ input: String) -> String {
        var t = input
        // Temperatures and angles. "1 degree" stays singular.
        t = replace(t, #"(\d)[ \t]*(?:°[ \t]?C|℃)(?![\p{L}])"#, "$1 degrees Celsius")
        t = replace(t, #"(\d)[ \t]*(?:°[ \t]?F|℉)(?![\p{L}])"#, "$1 degrees Fahrenheit")
        t = replace(t, #"(?<![\d.,])1[ \t]*°"#, "1 degree")
        t = replace(t, #"(\d)[ \t]*°"#, "$1 degrees")
        t = t.replacingOccurrences(of: "°", with: " degrees ")
        for unit in units {
            let pattern = #"(?<![\p{L}\p{N}.,])(\d+(?:[.,]\d+)*)[ \t]*(?:"#
                + unit.pattern + #")(?![\p{L}\p{N}²³/^])"#
            t = replace(t, pattern) { m, ns in
                let number = ns.substring(with: m.range(at: 1))
                return number + " " + (number == "1" ? unit.singular : unit.plural)
            }
        }
        // Remaining exponents ("mc²", "x³"). Misaki drops the glyph and
        // FluidAudio's NFKD turns it into a plain digit ("mc2").
        t = replace(t, #"(?<=[\p{L}\p{N})])²"#, " squared")
        t = replace(t, #"(?<=[\p{L}\p{N})])³"#, " cubed")
        // Approximation and arithmetic symbols that G2P silently drops.
        t = replace(t, #"~[ \t]*(?=\d)"#, "about ")
        t = t.replacingOccurrences(of: "~", with: " ")
        t = replace(t, #"≈[ \t]*"#, "about ")
        t = replace(t, #"[ \t]*±[ \t]*"#, " plus or minus ")
        t = replace(t, #"(?<=\d)[ \t]*×[ \t]*(?=\d)"#, " times ")
        t = replace(t, #"[ \t]*×[ \t]*"#, " by ")
        t = replace(t, #"(?<=\d)[ \t]*%"#, " percent")
        t = replace(t, #"[ \t]*(?:→|⟶)[ \t]*"#, " to ")
        return t
    }

    // MARK: - Layer 9: route abbreviations

    /// Highway prefixes only expand in route form — immediately followed by
    /// a 1-3 digit route number. The old unbounded substring replaces turned
    /// "the US Senate" into "the U.S. Route Senate" and "World War I-era"
    /// into "World War Interstate era".
    static func expandRouteAbbreviations(_ input: String) -> String {
        var t = input
        let rules: [(String, String)] = [
            // Route emitter (Router.turnByTurn) prints OSM road names, which
            // carry refs as "US 101", "CA 82", "I-280", "SR 17", "Hwy 1".
            (#"\bCA[ -]?(?=\d{1,3}\b)"#, "California State Route "),
            (#"\bUS[ -]?(?=\d{1,3}\b)"#, "U.S. Route "),
            (#"\bI-(?=\d{1,3}\b)"#, "Interstate "),
            (#"\bSR[ -]?(?=\d{1,3}\b)"#, "State Route "),
            (#"\bHwy\b\.?"#, "Highway"),
            (#"\bAve\."#, "Avenue"), (#"\bBlvd\."#, "Boulevard"),
            (#"\bRd\."#, "Road"), (#"\bLn\."#, "Lane"),
            (#"\bCt\."#, "Court"), (#"\bPl\."#, "Place"), (#"\bPkwy\."#, "Parkway"),
            (#"\bExpwy\."#, "Expressway"), (#"\bExpy\."#, "Expressway"),
            // `Dr.` and `St.` are honorific/saint in prose ("Dr. Vladimir",
            // "St. Petersburg"). Expand only in the route forms we emit:
            // before a comma, a distance/continuation word, or the end.
            (#"\bDr\.(?=\s*(?:,|$|\d|for\b|toward\b|then\b|and\b))"#, "Drive"),
            (#"\bSt\.(?=\s*(?:,|$|\d|for\b|toward\b|then\b|and\b))"#, "Street"),
        ]
        for (pattern, template) in rules { t = replace(t, pattern, template) }
        return t
    }

    // MARK: - Layer 10: Kokoro/Misaki workarounds

    static func applyKokoroG2PWorkarounds(_ input: String) -> String {
        var t = input
        // Version strings: "iOS 17.2.1" → "17 point 2 point 1". Misaki would
        // otherwise read a multi-dot number as bare digits with no "point".
        t = replace(t, #"(?<![\p{L}\p{N}.,$£€])\d+(?:\.\d+){2,}(?![\p{L}\p{N}]|\.\d)"#) { m, ns in
            ns.substring(with: m.range).replacingOccurrences(of: ".", with: " point ")
        }
        // Clock times written with a dot ("10.30 am") are times, not decimals.
        t = replace(t, #"(?<![\p{L}\p{N}.,])(\d{1,2})\.(\d{2})(?=[ \t]*(?i:a\.?m\.?|p\.?m\.?)(?![\p{L}]))"#, "$1 $2")
        // Decimals: Kokoro's G2P once collapsed "22.4" to silence, so
        // "22.4 miles" was read as "about miles". "22 point 4" is reliable.
        // Currency amounts ("$2.50") are excluded: Misaki reads them as
        // dollars and cents only while the dot is intact.
        t = replace(t, #"(?<![\p{L}\p{N}.,$£€])(\d[\d,]*)\.(\d+)(?![.\d])"#, "$1 point $2")
        // Parenthesised notes confuse G2P ("(unnamed road)" → "memenax").
        // Keep the content, turn the brackets into a comma pause. Misaki
        // `[word](/IPA/)` overrides were protected before this layer runs.
        t = t.replacingOccurrences(of: "(", with: ", ")
        t = t.replacingOccurrences(of: ")", with: "")
        // Misaki treats intra-word hyphens as phrase breaks ("deep-dish" →
        // "deep, dish"). Letters only, so "2024-2025" and "-5" survive.
        t = replace(t, #"(?<=\p{L})-(?=\p{L})"#, " ")
        return t
    }

    // MARK: - Final tidy

    static func tidyWhitespace(_ input: String) -> String {
        var t = replace(input, #"[ \t]{2,}"#, " ")
        t = replace(t, #"[ \t]+([,.;:!?])"#, "$1")
        t = replace(t, #",(?:[ \t]*,)+"#, ",")
        t = replace(t, #"(?m)^[ \t]+|[ \t]+$"#, "")
        t = t.trimmingCharacters(in: .whitespacesAndNewlines)
        // A chunk that began with "(" in Kokoro mode would start with ", ".
        while let first = t.first, ",;".contains(first) {
            t.removeFirst()
            t = t.trimmingCharacters(in: .whitespaces)
        }
        return t
    }

    // MARK: - Regex helpers

    static func replace(
        _ s: String, _ pattern: String, _ template: String,
        options: NSRegularExpression.Options = []
    ) -> String {
        guard let re = RegexCache.shared.compiled(pattern, options: options) else {
            assertionFailure("Invalid speech regex: \(pattern)")
            return s
        }
        return re.stringByReplacingMatches(
            in: s, range: NSRange(s.startIndex..., in: s), withTemplate: template)
    }

    /// Replace each match with `transform`'s result; nil keeps the match.
    static func replace(
        _ s: String, _ pattern: String,
        options: NSRegularExpression.Options = [],
        _ transform: (NSTextCheckingResult, NSString) -> String?
    ) -> String {
        guard let re = RegexCache.shared.compiled(pattern, options: options) else {
            assertionFailure("Invalid speech regex: \(pattern)")
            return s
        }
        let ns = s as NSString
        let matches = re.matches(in: s, range: NSRange(location: 0, length: ns.length))
        guard !matches.isEmpty else { return s }
        var out = ""
        var cursor = 0
        for m in matches {
            guard let replacement = transform(m, ns) else { continue }
            out += ns.substring(with: NSRange(location: cursor, length: m.range.location - cursor))
            out += replacement
            cursor = m.range.location + m.range.length
        }
        out += ns.substring(from: cursor)
        return out
    }
}
