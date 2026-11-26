import XCTest
@testable import MCPZimKit

/// Device capture 2026-11-26: "Tell me about the great Lithuania" missed and
/// offered three titles; the spoken reply "Duchy of Lithuania" came back as
/// "Dutch of Lithuania" and ran a 53 s model search loop instead of opening
/// the offered article.
final class MisheardSuggestionTests: XCTestCase {
    private let missResult: [String: Any] = [
        "error": "Article identity needs confirmation", "ambiguous": true,
        "resolution": "unconfirmed_title", "requested_title": "the great lithuania",
        "suggestions": ["Great Chancellor of Lithuania", "Great Chorazy of Lithuania",
                        "Great Duchy of Lithuania"],
        "disambiguation": [
            ["title": "Great Chancellor of Lithuania", "path": "A/Great_Chancellor_of_Lithuania", "zim": "wiki.zim"],
            ["title": "Great Chorazy of Lithuania", "path": "A/Great_Chorazy_of_Lithuania", "zim": "wiki.zim"],
            ["title": "Great Duchy of Lithuania", "path": "A/Great_Duchy_of_Lithuania", "zim": "wiki.zim"],
        ],
    ]

    private var offers: [DiscoveryThread] { ArticleMissChoices.threads(fromMissResult: missResult) }

    func testMissOffersBecomeCardsWithArchiveIdentity() {
        let cards = offers
        XCTAssertEqual(cards.map(\.label), ["Great Chancellor of Lithuania",
            "Great Chorazy of Lithuania", "Great Duchy of Lithuania"])
        XCTAssertEqual(cards[2].zim, "wiki.zim")
        XCTAssertEqual(cards[2].zimPath, "A/Great_Duchy_of_Lithuania")
        XCTAssertEqual(cards[2].source, .wikilink)
        XCTAssertEqual(ConversationSuggestionSelection.action(cards[2]),
                       "Tell me about Great Duchy of Lithuania")
        // A plain miss carries titles only; they still become cards.
        let bare = ArticleMissChoices.threads(fromMissResult: ["suggestions": ["Vilnius", "Vilnius"]])
        XCTAssertEqual(bare.map(\.label), ["Vilnius"])
        XCTAssertNil(bare[0].zim)
        XCTAssertTrue(ArticleMissChoices.threads(fromMissResult: [:]).isEmpty)
    }

    func testRemisheardSpokenReplyPicksTheOfferedTitle() {
        for spoken in ["Dutch of Lithuania", "Duchy of Lithuania", "the Duchy of Lithuania",
                       "Tell me about the Dutch of Lithuania", "grand Duchy of Lithuania",
                       "I meant Great Dutch of Lithuania", "great duchy of lithuana"] {
            XCTAssertEqual(ConversationSuggestionSelection.selection(
                for: spoken, suggestions: offers)?.label, "Great Duchy of Lithuania", spoken)
        }
    }

    func testNewQuestionsAndUnrelatedNamesAreNotSwallowed() {
        for spoken in ["Lithuania", "history of Lithuania", "What ended the Duchy of Lithuania?",
                       "Who led the Duchy of Lithuania", "great wall of China",
                       "Tell me about Poland", "Dutch Republic",
                       "Tell me about the Duchy of Lithuania and its wars with Muscovy"] {
            XCTAssertNil(ConversationSuggestionSelection.selection(
                for: spoken, suggestions: offers), spoken)
        }
    }

    func testAmbiguousNearMatchesAreNotGuessed() {
        let twins = ["Duchy of Lithuania", "Duchy of Livonia"].map {
            DiscoveryThread(label: $0, kind: .topic, source: .wikilink, prompt: "Tell me about \($0)")
        }
        // "Lithuania" and "Livonia" are both too far from "Lithonia" to count,
        // and a reply that fits both equally must not pick one.
        XCTAssertNil(ConversationSuggestionSelection.selection(for: "Dutch of Lithonia", suggestions: twins))
        XCTAssertEqual(ConversationSuggestionSelection.selection(
            for: "Dutch of Livonia", suggestions: twins)?.label, "Duchy of Livonia")
    }

    func testSectionAndPlaceCardsNeverFuzzyMatch() {
        let section = DiscoveryThread(label: "Grand Duchy era", kind: .topic, source: .section,
            prompt: "What happened in the Grand Duchy era?")
        let place = DiscoveryThread(label: "Duchy of Lithuania Museum", kind: .place,
            source: .nearbyPlace, prompt: "Show me Duchy of Lithuania Museum on the map")
        XCTAssertNil(ConversationSuggestionSelection.selection(for: "grand dutchy era", suggestions: [section]))
        XCTAssertNil(ConversationSuggestionSelection.selection(for: "Dutch of Lithuania museum", suggestions: [place]))
    }

    func testNearSpellingNeedsSameInitialAndLength() {
        XCTAssertTrue(ConversationSuggestionSelection.nearSpelling("dutch", "duchy"))
        XCTAssertTrue(ConversationSuggestionSelection.nearSpelling("lithuana", "lithuania"))
        XCTAssertFalse(ConversationSuggestionSelection.nearSpelling("war", "was"))
        XCTAssertFalse(ConversationSuggestionSelection.nearSpelling("great", "grand"))
        XCTAssertFalse(ConversationSuggestionSelection.nearSpelling("dutch", "butch"))
        XCTAssertEqual(ConversationSuggestionSelection.editDistance("", "abc", limit: 5), 3)
        XCTAssertEqual(ConversationSuggestionSelection.editDistance("abc", "", limit: 5), 3)
    }

    func testRecognizerHintsAreShortDistinctTitles() {
        let hints = SpeechRecognitionHints.phrases([
            "Great Duchy of Lithuania", "great duchy of lithuania", "Mercury (planet)",
            "Read full article", "How was it first detected?", "",
            String(repeating: "x", count: 80), "Vilnius.",
        ])
        XCTAssertEqual(hints, ["Great Duchy of Lithuania", "Mercury", "Vilnius"])
        let many = (0..<100).map { "Title \($0)" }
        XCTAssertEqual(SpeechRecognitionHints.phrases(many).count, SpeechRecognitionHints.maxPhrases)
    }
}
