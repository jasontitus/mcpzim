// SPDX-License-Identifier: MIT
//
// Never read non-English ZIM content with an English-only neural voice
// (kiwix-tauri `selectSpeechVoice` rule).

import XCTest
@testable import MCPZimKit

final class SpeechLanguagePolicyTests: XCTestCase {
    func testZimLanguageMetadataMapsToBCP47() {
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "eng"), "en")
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "fra"), "fr")
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "deu"), "de")
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "ger"), "de")
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "zho"), "zh")
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: " spa "), "es")
        // Multilingual archives list the primary language first.
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "fra,eng"), "fr")
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "eng,fra"), "en")
        // Already BCP-47.
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "pt-BR"), "pt-BR")
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "en_GB"), "en-GB")
        // Outside the table: Foundation's ISO 639 data.
        XCTAssertEqual(SpeechLanguagePolicy.bcp47(fromZimLanguage: "yor"), "yo")
        for unknown in ["", "mul", "und", "12", "english language", "zzzz"] {
            XCTAssertNil(SpeechLanguagePolicy.bcp47(fromZimLanguage: unknown), unknown)
        }
    }

    func testOnlyEnglishContentMayUseTheNeuralVoice() {
        XCTAssertEqual(SpeechLanguagePolicy.route(zimLanguage: "eng"), .neural)
        XCTAssertEqual(SpeechLanguagePolicy.route(zimLanguage: "eng,fra"), .neural)
        XCTAssertEqual(SpeechLanguagePolicy.route(contentLanguage: "en-GB"), .neural)
        XCTAssertEqual(SpeechLanguagePolicy.route(zimLanguage: "fra"), .system(languageCode: "fr"))
        XCTAssertEqual(SpeechLanguagePolicy.route(zimLanguage: "deu"), .system(languageCode: "de"))
        XCTAssertEqual(SpeechLanguagePolicy.route(contentLanguage: "pt-BR"), .system(languageCode: "pt-BR"))
    }

    func testMissingMetadataKeepsTheCurrentVoice() {
        // Assistant prose and archives without Language metadata stay on the
        // user's voice; only positively identified foreign content switches.
        XCTAssertEqual(SpeechLanguagePolicy.route(contentLanguage: nil), .neural)
        XCTAssertEqual(SpeechLanguagePolicy.route(zimLanguage: ""), .neural)
        XCTAssertEqual(SpeechLanguagePolicy.route(zimLanguage: "mul"), .neural)
    }
}
