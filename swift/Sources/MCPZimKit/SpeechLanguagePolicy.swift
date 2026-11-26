// SPDX-License-Identifier: MIT
//
// Which voice may read content in a given language.
//
// Kokoro and Supertonic are English-only neural voices: handed French or
// German prose they produce English phonemes for every word, which is worse
// than any system voice. The rule (ported from kiwix-tauri's
// `selectSpeechVoice`) is: never fall back to an English neural voice for
// another language. Content from a ZIM whose `Language` metadata is not
// English is spoken by AVSpeechSynthesizer in that language.
//
// ZIM `Language` metadata is ISO 639-3 ("eng", "fra", "deu"), sometimes a
// comma-separated list for multilingual archives ("eng,fra"; the first entry
// is the primary language). AVSpeechSynthesisVoice wants BCP-47 ("fr").

import Foundation

public enum SpeechLanguagePolicy {

    public enum VoiceRoute: Equatable, Sendable {
        /// The user's selected (English) neural voice.
        case neural
        /// AVSpeechSynthesizer with this BCP-47 language code.
        case system(languageCode: String)
    }

    /// ISO 639-3 (and 639-2/B) → BCP-47 primary subtag for the languages
    /// Kiwix publishes Wikipedia in most. Codes outside the table fall back
    /// to Foundation's `Locale.LanguageCode` alpha-2 mapping.
    private static let iso639_3: [String: String] = [
        "afr": "af", "ara": "ar", "ben": "bn", "bul": "bg", "cat": "ca", "ces": "cs",
        "cze": "cs", "cym": "cy", "wel": "cy", "dan": "da", "deu": "de", "ger": "de",
        "ell": "el", "gre": "el", "eng": "en", "epo": "eo", "est": "et", "eus": "eu",
        "baq": "eu", "fas": "fa", "per": "fa", "fin": "fi", "fra": "fr", "fre": "fr",
        "gle": "ga", "glg": "gl", "heb": "he", "hin": "hi", "hrv": "hr", "hun": "hu",
        "hye": "hy", "arm": "hy", "ind": "id", "isl": "is", "ice": "is", "ita": "it",
        "jpn": "ja", "kat": "ka", "geo": "ka", "kor": "ko", "lav": "lv", "lit": "lt",
        "mar": "mr", "msa": "ms", "may": "ms", "nld": "nl", "dut": "nl", "nob": "nb",
        "nno": "nn", "nor": "nb", "pol": "pl", "por": "pt", "ron": "ro", "rum": "ro",
        "rus": "ru", "slk": "sk", "slo": "sk", "slv": "sl", "spa": "es", "srp": "sr",
        "swa": "sw", "swe": "sv", "tam": "ta", "tel": "te", "tha": "th", "tur": "tr",
        "ukr": "uk", "urd": "ur", "vie": "vi", "zho": "zh", "chi": "zh",
    ]

    /// BCP-47 language for a ZIM `Language` metadata value, or nil when the
    /// value is empty or not a recognisable language ("mul", "und", junk).
    public static func bcp47(fromZimLanguage raw: String) -> String? {
        let first = raw.split(whereSeparator: { $0 == "," || $0 == ";" || $0.isWhitespace })
            .first.map(String.init) ?? ""
        let code = first.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !code.isEmpty else { return nil }
        let lower = code.lowercased()
        if ["mul", "und", "zxx", "mis"].contains(lower) { return nil }
        // Already BCP-47 ("en", "pt-BR", "zh_Hans").
        let primary = lower.split(whereSeparator: { $0 == "-" || $0 == "_" })
            .first.map(String.init) ?? lower
        if primary.count == 2, primary.allSatisfy({ $0.isASCII && $0.isLetter }) {
            return code.replacingOccurrences(of: "_", with: "-")
        }
        guard primary.count == 3, primary.allSatisfy({ $0.isASCII && $0.isLetter }) else {
            return nil
        }
        if let mapped = iso639_3[primary] { return mapped }
        if let alpha2 = Locale.LanguageCode(primary).identifier(.alpha2) { return alpha2 }
        return nil
    }

    /// True for any English variant ("en", "en-GB"). Unknown (nil) content
    /// language is treated as English: assistant prose is English and the
    /// existing voice behaviour must not change when metadata is missing.
    public static func isEnglish(_ bcp47: String?) -> Bool {
        guard let bcp47 else { return true }
        let primary = bcp47.lowercased()
            .split(whereSeparator: { $0 == "-" || $0 == "_" }).first.map(String.init) ?? ""
        return primary == "en" || primary.isEmpty
    }

    /// Voice route for speech whose source content is in `contentLanguage`
    /// (BCP-47, nil = assistant English).
    public static func route(contentLanguage: String?) -> VoiceRoute {
        guard let contentLanguage, !isEnglish(contentLanguage) else { return .neural }
        return .system(languageCode: contentLanguage)
    }

    /// Convenience: route straight from ZIM `Language` metadata.
    public static func route(zimLanguage: String) -> VoiceRoute {
        route(contentLanguage: bcp47(fromZimLanguage: zimLanguage))
    }
}
