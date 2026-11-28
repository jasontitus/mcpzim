// SPDX-License-Identifier: MIT
//
// Regressions from the 2026-11-27 conversation-logic review. Each test pins
// the utterance that was misrouted AND the nearest utterances that must keep
// their existing routing, so a future heuristic tweak can't trade one
// misfire for another.

import XCTest
@testable import MCPZimKit

final class ConversationRoutingReviewTests: XCTestCase {

    private let here = (lat: 37.44, lon: -122.15)

    private func placesFocus() -> ConversationFocus {
        var f = ConversationFocus()
        f.beginUserTurn()
        f.setLastList([
            FocusEntity(name: "Blue Bottle Coffee", kind: .place, lat: 37.45, lon: -122.16),
            FocusEntity(name: "Philz Coffee", kind: .place, lat: 37.46, lon: -122.17),
            FocusEntity(name: "Coupa Cafe", kind: .place, lat: 37.47, lon: -122.18),
        ])
        f.beginUserTurn()
        return f
    }

    private func topicFocus(_ name: String) -> ConversationFocus {
        var f = ConversationFocus()
        f.beginUserTurn()
        f.remember(FocusEntity(name: name, kind: .topic))
        f.beginUserTurn()
        return f
    }

    // MARK: 1. Ordinal picks inside ordinary verbs

    func testOrdinalPickInsideNavigationVerbs() {
        let f = placesFocus()
        for q in ["Take me to the second one", "Navigate to the second one",
                  "Directions to the second one", "Get me to the second one"] {
            let i = IntentRouter.classify(q, currentLocation: here, focus: f)
            XCTAssertEqual(i?.toolName, "route_from_places", q)
            XCTAssertEqual(i?.args["destination"], .string("Philz Coffee"), q)
        }
        let far = IntentRouter.classify("How far is the second one?", currentLocation: here, focus: f)
        XCTAssertEqual(far?.toolName, "distance_to")
        XCTAssertEqual(far?.args["place"], .string("Philz Coffee"))
    }

    func testOrdinalPickWithAndOrMoreAbout() {
        let f = placesFocus()
        XCTAssertEqual(
            ReferenceResolver.resolve("And the third one?", focus: f).boundEntity?.name,
            "Coupa Cafe")
        XCTAssertEqual(
            ReferenceResolver.resolve("Tell me more about the second one", focus: f).boundEntity?.name,
            "Philz Coffee")
        XCTAssertEqual(
            ReferenceResolver.resolve("where is the first one", focus: f).boundEntity?.name,
            "Blue Bottle Coffee")
    }

    func testOrdinalWordsInsideATopicAreNotPicks() {
        let f = placesFocus()
        for q in ["first of all, tell me about architecture",
                  "tell me about the first world war",
                  "how far is the first moon landing site"] {
            if case .listSelection = ReferenceResolver.resolve(q, focus: f).binding {
                XCTFail("must not pick a list item: \(q)")
            }
        }
    }

    func testPronounFollowUpAboutAPersonIsNotRouted() {
        // "navigate" alone is not a route cue: "how did he navigate …".
        var f = placesFocus()
        f.remember(FocusEntity(name: "Napoleon", kind: .topic))
        let i = IntentRouter.classify("How did he navigate the politics?", focus: f)
        XCTAssertNotEqual(i?.toolName, "route_from_places")
    }

    // MARK: 2. Comparison cues

    private func comparisonFocus() -> ConversationFocus {
        var f = ConversationFocus()
        f.beginUserTurn()
        f.setLastList([
            FocusEntity(name: "World War I", kind: .topic),
            FocusEntity(name: "World War II", kind: .topic),
        ], kind: .comparison)
        f.beginUserTurn()
        return f
    }

    func testComparisonCueNeedsWholeWord() {
        let f = comparisonFocus()
        for q in ["Teach me about trench warfare", "How do I reach the Golden Gate Bridge?",
                  "Is there a beach nearby?"] {
            XCTAssertNotEqual(IntentRouter.classify(q, currentLocation: here, focus: f)?.toolName,
                              "compare_articles", q)
        }
        // Still recognised: whole-word "each" / "both".
        XCTAssertEqual(IntentRouter.classify("How many died in each?", focus: f)?.toolName,
                       "compare_articles")
        XCTAssertEqual(IntentRouter.classify("Who fought in both?", focus: f)?.toolName,
                       "compare_articles")
    }

    func testComparisonExpiresWhenTheSubjectMovesOn() {
        var f = comparisonFocus()
        f.remember(FocusEntity(name: "Treaty of Versailles", kind: .topic))
        f.beginUserTurn()
        XCTAssertNotEqual(
            IntentRouter.classify("Who signed it on both sides?", focus: f)?.toolName,
            "compare_articles")
        // Picking one of the pair keeps the comparison alive.
        var g = comparisonFocus()
        g.remember(FocusEntity(name: "World War II", kind: .topic))
        g.beginUserTurn()
        XCTAssertEqual(IntentRouter.classify("How many were killed in each?", focus: g)?.toolName,
                       "compare_articles")
    }

    // MARK: 3. Existential "there"

    func testExistentialThereDoesNotBindTheRememberedPlace() {
        var f = ConversationFocus()
        f.beginUserTurn()
        f.remember(FocusEntity(name: "Stanford University", kind: .place, lat: 37.43, lon: -122.17))
        f.beginUserTurn()
        let i = IntentRouter.classify("Is there a coffee shop nearby?", currentLocation: here, focus: f)
        XCTAssertEqual(i?.toolName, "near_places")
        XCTAssertEqual(i?.args["kinds"], .array([.string("coffee shop")]))
        XCTAssertEqual(i?.args["lat"], .double(here.lat))
        XCTAssertEqual(
            ReferenceResolver.resolve("Are there any pharmacies around?", focus: f).boundEntity, nil)
        // The locative reading still binds.
        XCTAssertEqual(
            ReferenceResolver.resolve("what's near there?", focus: f).boundEntity?.name,
            "Stanford University")
        XCTAssertEqual(
            ReferenceResolver.resolve("is there a cafe near there?", focus: f).boundEntity?.name,
            "Stanford University")
    }

    // MARK: 4. Relative "that"

    func testRelativeThatDoesNotOverrideAnExplicitSubject() {
        let f = topicFocus("Napoleon")
        XCTAssertNil(ReferenceResolver.resolve(
            "Tell me about the bridge that collapsed in Baltimore", focus: f).boundEntity)
        XCTAssertNil(ReferenceResolver.resolve(
            "Who was the scientist that discovered penicillin?", focus: f).boundEntity)
        // Demonstrative "that" still points back.
        for q in ["who built that", "tell me about that battle", "what was the outcome of that"] {
            XCTAssertEqual(ReferenceResolver.resolve(q, focus: f).boundEntity?.name, "Napoleon", q)
        }
    }

    // MARK: 5. "<request> near me"

    func testNearMeStripsRequestWrappers() {
        let cases: [(String, String)] = [
            ("Is there a pharmacy near me", "pharmacy"),
            ("What restaurants are near me", "restaurant"),
            ("Is there a coffee shop around here", "coffee shop"),
            ("More coffee shops near me", "coffee shop"),
            ("I need a pharmacy near me", "pharmacy"),
            ("bars near me", "bar"),
        ]
        for (q, kind) in cases {
            let i = IntentRouter.classify(q, currentLocation: here)
            XCTAssertEqual(i?.toolName, "near_places", q)
            XCTAssertEqual(i?.args["kinds"], .array([.string(kind)]), q)
        }
    }

    func testNearMeQuestionsAreNotCategories() {
        for q in ["How far is the hospital near me", "Is there anything near me",
                  "Where can I park near me"] {
            let i = IntentRouter.classify(q, currentLocation: here)
            if i?.toolName == "near_places" {
                XCTFail("question misread as a category: \(q) → \(String(describing: i?.args["kinds"]))")
            }
        }
    }

    // MARK: 6. "nearest X <anchor>"

    func testNearestWithNamedAnchorSearchesAroundTheAnchor() {
        let i = IntentRouter.classify("Nearest pharmacy in Palo Alto", currentLocation: here)
        XCTAssertEqual(i?.toolName, "near_named_place")
        XCTAssertEqual(i?.args["place"], .string("palo alto"))
        XCTAssertEqual(i?.args["kinds"], .array([.string("pharmacy")]))
    }

    func testNearestNonCategoryWithAnchorIsNotAMapSearch() {
        for q in ["What is the closest planet to the sun", "What's the closest airport to Yosemite",
                  "nearest coffee shop to my hotel"] {
            XCTAssertNil(IntentRouter.classify(q, currentLocation: here), q)
        }
    }

    func testNearestWithoutAnchorStillUsesGPS() {
        for (q, kind) in [("nearest coffee shop to me", "coffee shop"),
                          ("nearest place to eat", "place to eat"),
                          ("nearby restaurants in the area", "restaurant")] {
            let i = IntentRouter.classify(q, currentLocation: here)
            XCTAssertEqual(i?.toolName, "near_places", q)
            XCTAssertEqual(i?.args["kinds"], .array([.string(kind)]), q)
        }
    }

    // MARK: 7. Slash-IPA scrubber

    func testSlashIPAScrubberKeepsProseBetweenOrdinarySlashes() {
        let text = ArticleSections.stripHTML(
            "<p>Trains run at 200 km/h between Copenhagen and Malmö, crossing near Dragør, and at 160 km/h elsewhere.</p>")
        XCTAssertTrue(text.contains("Copenhagen and Malmö, crossing near Dragør"), text)
        let dates = ArticleSections.stripHTML(
            "<p>He ruled 661/41 AH; Muʿāwiya died in 680/60 AH and/or later on Oʻahu.</p>")
        XCTAssertTrue(dates.contains("Muʿāwiya died"), dates)
        XCTAssertTrue(dates.contains("Oʻahu"), dates)
    }

    func testSlashIPAScrubberStillStripsTranscriptions() {
        let text = ArticleSections.stripHTML(
            "<p>California (/ˌkælɪˈfɔːrniə/) is a state. New York /njuː ˈjɔːrk/ is a city. Madrid [maˈðɾið] is a capital.</p>")
        XCTAssertFalse(text.contains("ˈ"), text)
        XCTAssertTrue(text.contains("California"), text)
        XCTAssertTrue(text.contains("is a state"), text)
        XCTAssertTrue(text.contains("is a capital"), text)
    }

    // MARK: 8. Stale list

    func testOldListDoesNotHijackANewTopic() {
        var f = ConversationFocus()
        f.beginUserTurn()
        f.setLastList([
            FocusEntity(name: "King's Chapel", kind: .place),
            FocusEntity(name: "Trinity Church", kind: .place),
        ])
        f.beginUserTurn()
        f.remember(FocusEntity(name: "Michelangelo", kind: .topic))
        f.beginUserTurn()
        XCTAssertNotEqual(
            ReferenceResolver.resolve("Tell me about the chapel", focus: f).boundEntity?.name,
            "King's Chapel")
        XCTAssertNotEqual(
            ReferenceResolver.resolve("Trinity Church", focus: f).boundEntity?.name,
            "Trinity Church")
        // Ordinals are explicit selectors and still reach the list.
        XCTAssertEqual(
            ReferenceResolver.resolve("the second one", focus: f).boundEntity?.name,
            "Trinity Church")
    }

    func testListStaysLiveRightAfterItIsShownOrWhileAPickIsPrimary() {
        var f = ConversationFocus()
        f.beginUserTurn()
        f.setLastList([
            FocusEntity(name: "City Museum", kind: .place),
            FocusEntity(name: "Grace Cathedral", kind: .place),
        ])
        f.beginUserTurn()
        XCTAssertEqual(
            ReferenceResolver.resolve("tell me about the cathedral", focus: f).boundEntity?.name,
            "Grace Cathedral")
        // User picked the cathedral and kept going: the list is still in hand.
        f.remember(FocusEntity(name: "Grace Cathedral", kind: .topic))
        f.beginUserTurn()
        f.beginUserTurn()
        XCTAssertEqual(
            ReferenceResolver.resolve("tell me about the museum", focus: f).boundEntity?.name,
            "City Museum")
    }

    func testResetClearsListTurn() {
        var f = ConversationFocus()
        for _ in 0..<5 { f.beginUserTurn() }
        f.setLastList([FocusEntity(name: "A", kind: .place)])
        XCTAssertEqual(f.lastListTurn, 5)
        f.reset()
        XCTAssertEqual(f.lastListTurn, 0)
        XCTAssertFalse(f.listIsInHand)
    }

    // MARK: 9. "nearby" is navigational

    func testTrailingNearbyIsNavigational() {
        for q in ["Is there a coffee shop nearby?", "pharmacy close by", "any good bars near by",
                  "nearby", "what's close to me"] {
            XCTAssertEqual(QueryComplexity.classify(q), .navigational, q)
        }
        XCTAssertNotEqual(QueryComplexity.classify("Tell me about the nearby Andromeda galaxy"),
                          .navigational)
    }

    // MARK: 10. Corrections keep focus and mode

    func testCorrectionReroutesWithFocus() {
        let f = placesFocus()
        let i = IntentRouter.classify("No, I meant the second one", focus: f)
        XCTAssertEqual(i?.toolName, "article_overview")
        XCTAssertEqual(i?.args["title"], .string("Philz Coffee"))
    }

    func testCorrectionReroutesWithMode() {
        let auto = IntentRouter.classify("I meant what's in Georgetown")
        XCTAssertEqual(auto?.toolName, "near_named_place")
        let enc = IntentRouter.classify("I meant what's in Georgetown", mode: .encyclopedia)
        XCTAssertEqual(enc?.toolName, "article_overview")
    }

    // MARK: 11. Doubled names

    func testCollapseStutterKeepsDoubledNames() {
        for name in ["duran duran", "bora bora", "walla walla", "sirhan sirhan", "pago pago"] {
            XCTAssertEqual(IntentRouter.collapseStutter(name), name)
        }
        XCTAssertEqual(
            IntentRouter.classify("Tell me about Duran Duran")?.args["title"],
            .string("duran duran"))
        // Function-word echoes still collapse.
        XCTAssertEqual(IntentRouter.collapseStutter("the the war"), "the war")
        XCTAssertEqual(IntentRouter.collapseStutter("tell me about about rome"), "tell me about rome")
    }

    // MARK: 12. Questions to the assistant

    func testSmallTalkIsNotBoundToTheSubject() {
        let f = topicFocus("Napoleon")
        for q in ["Who are you?", "What can you do?", "How are you?", "What's your name?"] {
            XCTAssertNil(ReferenceResolver.resolve(q, focus: f).boundEntity, q)
            XCTAssertNotEqual(IntentRouter.classify(q, focus: f)?.args["title"],
                              .string("Napoleon"), q)
        }
        XCTAssertNil(IntentRouter.classify("Who are you?"))
        // Ordinary follow-ups addressed through "you" still bind.
        XCTAssertEqual(
            ReferenceResolver.resolve("what do you know about it", focus: f).boundEntity?.name,
            "Napoleon")
        XCTAssertEqual(
            ReferenceResolver.resolve("can you tell me more about him", focus: f).boundEntity?.name,
            "Napoleon")
        XCTAssertEqual(ReferenceResolver.resolve("why?", focus: f).boundEntity?.name, "Napoleon")
    }

    // MARK: - Second review (adversarial pass on the fixes above)

    private func napoleonThreadsFocus(staleList: Bool) -> ConversationFocus {
        var f = ConversationFocus()
        if staleList {
            f.beginUserTurn()
            f.setLastList([
                FocusEntity(name: "Blue Bottle Coffee", kind: .place, lat: 37.45, lon: -122.16),
                FocusEntity(name: "Paris Baguette", kind: .place, lat: 37.48, lon: -122.19),
            ])
        }
        f.beginUserTurn()
        f.remember(FocusEntity(name: "Louvre", kind: .place, lat: 48.86, lon: 2.33))
        f.beginUserTurn()
        f.remember(FocusEntity(name: "Napoleon", kind: .topic))
        f.setThreads([
            DiscoveryThread(label: "Napoleon III", kind: .topic, source: .wikilink),
            DiscoveryThread(label: "Battle of Waterloo", kind: .topic, source: .wikilink),
            DiscoveryThread(label: "Paris Commune", kind: .topic, source: .wikilink),
        ])
        f.beginUserTurn()
        return f
    }

    func testBareNameIsNotTheLongerThreadItPrefixes() {
        let f = napoleonThreadsFocus(staleList: false)
        for (q, title) in [("tell me about napoleon", "napoleon"), ("tell me about Paris", "paris")] {
            let i = IntentRouter.classify(q, currentLocation: here, focus: f)
            XCTAssertEqual(i?.args["title"], .string(title), q)
        }
        // Selectors and full names still pick threads.
        XCTAssertEqual(ReferenceResolver.resolve("tell me about the battle", focus: f).boundEntity?.name,
                       "Battle of Waterloo")
        XCTAssertEqual(ReferenceResolver.resolve("Napoleon III", focus: f).boundEntity?.name,
                       "Napoleon III")
        XCTAssertEqual(ReferenceResolver.resolve("waterloo", focus: f).boundEntity?.name,
                       "Battle of Waterloo")
    }

    func testThreadsStayOffWhileAnyListExists() {
        // An older places list switched thread matching off before the first
        // review's fix; switching it back on let "napoleon" become "Napoleon III".
        let f = napoleonThreadsFocus(staleList: true)
        XCTAssertNotEqual(ReferenceResolver.resolve("tell me about napoleon", focus: f).boundEntity?.name,
                          "Napoleon III")
        XCTAssertNotEqual(ReferenceResolver.resolve("tell me about the commune", focus: f).boundEntity?.name,
                          "Paris Commune")
    }

    func testCorrectionDoesNotPickAThread() {
        let f = napoleonThreadsFocus(staleList: false)
        let i = IntentRouter.classify("no I meant paris", currentLocation: here, focus: f)
        XCTAssertNotEqual(i?.args["title"], .string("Paris Commune"))
    }

    func testTakeMeToATopicNeverRoutesToAnUnrelatedPlace() {
        // Starbucks (place), then the Eiffel Tower article.
        var f = ConversationFocus()
        f.beginUserTurn(); f.remember(FocusEntity(name: "Starbucks", kind: .place, lat: 37.4, lon: -122.1))
        f.beginUserTurn(); f.remember(FocusEntity(name: "Eiffel Tower", kind: .topic))
        f.beginUserTurn()
        let i = IntentRouter.classify("take me to it", currentLocation: here, focus: f)
        XCTAssertNotEqual(i?.args["destination"], .string("Starbucks"))
        // A list pick remembered as its article title routes to the list item.
        var g = placesFocus()
        g.remember(FocusEntity(name: "Philz Coffee (Palo Alto)", kind: .topic))
        g.beginUserTurn()
        let r = IntentRouter.classify("take me to it", currentLocation: here, focus: g)
        XCTAssertEqual(r?.toolName, "route_from_places")
        XCTAssertEqual(r?.args["destination"], .string("Philz Coffee"))
    }

    func testThereRouteCuesBindThePlaceInFocus() {
        var f = ConversationFocus()
        f.beginUserTurn(); f.remember(FocusEntity(name: "Louvre", kind: .place, lat: 48.86, lon: 2.33))
        f.beginUserTurn()
        for q in ["take me there", "navigate there", "how do i get there"] {
            let i = IntentRouter.classify(q, currentLocation: here, focus: f)
            XCTAssertEqual(i?.toolName, "route_from_places", q)
            XCTAssertEqual(i?.args["destination"], .string("Louvre"), q)
        }
    }

    func testTrailingNearbyNeedsAPlaceSearchSubject() {
        for q in ["which galaxies are nearby", "which stars are nearby",
                  "is the andromeda galaxy nearby", "who is close to me"] {
            XCTAssertNotEqual(QueryComplexity.classify(q), .navigational, q)
            XCTAssertNotEqual(IntentRouter.classify(q, currentLocation: here)?.toolName,
                              "near_places", q)
        }
        for q in ["is there parking nearby", "are there any pharmacies nearby",
                  "is there anything interesting nearby", "any cafes nearby", "bakery nearby"] {
            XCTAssertEqual(QueryComplexity.classify(q), .navigational, q)
        }
    }

    func testExistentialNearbyKindsAreClean() {
        let parking = IntentRouter.classify("is there parking nearby", currentLocation: here)
        XCTAssertEqual(parking?.args["kinds"], .array([.string("parking")]))
        let pharmacies = IntentRouter.classify("are there any pharmacies around", currentLocation: here)
        XCTAssertEqual(pharmacies?.args["kinds"], .array([.string("pharmacy")]))
        for q in ["is there anything nearby", "is there anything interesting nearby",
                  "is there anything around"] {
            XCTAssertEqual(IntentRouter.classify(q, currentLocation: here)?.toolName,
                           "nearby_stories", q)
        }
        // "turn around" is not a search.
        XCTAssertNotEqual(IntentRouter.classify("turn around", currentLocation: here)?.toolName,
                          "near_places")
    }

    func testOfflineExistentialSearchesAroundThePlaceInFocus() {
        var f = ConversationFocus()
        f.beginUserTurn(); f.remember(FocusEntity(name: "Louvre", kind: .place, lat: 48.86, lon: 2.33))
        f.beginUserTurn()
        let cafe = IntentRouter.classify("is there a cafe nearby?", currentLocation: nil, focus: f)
        XCTAssertEqual(cafe?.toolName, "near_places")
        XCTAssertEqual(cafe?.args["center_name"], .string("Louvre"))
        XCTAssertEqual(cafe?.args["lat"], .double(48.86))
        let stories = IntentRouter.classify("is there anything interesting nearby", currentLocation: nil, focus: f)
        XCTAssertEqual(stories?.toolName, "nearby_stories")
        XCTAssertEqual(stories?.args["lat"], .double(48.86))
        // Not for non-categories, and not with a GPS fix.
        XCTAssertNil(IntentRouter.classify("are there any black holes nearby", currentLocation: nil, focus: f))
        let withFix = IntentRouter.classify("is there a cafe nearby?", currentLocation: here, focus: f)
        XCTAssertEqual(withFix?.args["lat"], .double(here.lat))
    }

    func testNearMeCategoryBehindAQuestionWord() {
        for (q, kind) in [("where is a pharmacy near me", "pharmacy"),
                          ("where are bakeries near me", "bakery"),
                          ("what about cafes near me", "cafe"),
                          ("how about a pub near here", "pub")] {
            let i = IntentRouter.classify(q, currentLocation: here)
            XCTAssertEqual(i?.toolName, "near_places", q)
            XCTAssertEqual(i?.args["kinds"], .array([.string(kind)]), q)
        }
        XCTAssertNil(IntentRouter.classify("how far is the hospital near me", currentLocation: here))
        for q in ["nearest coffee shop to where i am", "nearest hospital to where we are"] {
            let i = IntentRouter.classify(q, currentLocation: here)
            XCTAssertEqual(i?.toolName, "near_places", q)
            XCTAssertEqual(i?.args["lat"], .double(here.lat), q)
        }
    }

    func testDemonstrativeThatAfterAPrepositionStillBinds() {
        let f = topicFocus("Golden Gate Bridge")
        for q in ["what's the story behind that building", "did the romans build that wall",
                  "who painted the picture inside that church"] {
            XCTAssertEqual(ReferenceResolver.resolve(q, focus: f).boundEntity?.name,
                           "Golden Gate Bridge", q)
        }
    }

    func testListStaysLiveWhenThePickIsRememberedUnderAVariantName() {
        var f = placesFocus()
        f.remember(FocusEntity(name: "Philz Coffee (Palo Alto)", kind: .topic))
        f.beginUserTurn()
        XCTAssertTrue(f.listIsInHand)
        var g = placesFocus()
        g.remember(FocusEntity(name: "Coupa Cafe, Ramona Street", kind: .place, lat: 37.47, lon: -122.18))
        g.beginUserTurn()
        XCTAssertTrue(g.listIsInHand)
        XCTAssertTrue(FocusEntity.sameEntityName("The Louvre", "Louvre"))
        XCTAssertFalse(FocusEntity.sameEntityName("World War I", "World War II"))
    }

    func testBracketIPAStripsLongTranscriptionsButKeepsProse() {
        let picasso = ArticleSections.stripHTML(
            "<p>Picasso (Spanish: [ˈpaβlo ðjeɣo xoˈse fɾanˈθisko ðe ˈpawla xwan nepomuˈθeno maˈɾi.a ðe los reˈmeðjos θipɾiˈano ðe la santisima tɾiniˈðað ˈrwis i piˈkaso]) was a painter.</p>")
        XCTAssertFalse(picasso.contains("ˈ"), picasso)
        XCTAssertTrue(picasso.contains("was a painter"), picasso)
        let prose = ArticleSections.stripHTML("<p>The ferry [to Malmø] and the island [Oʻahu] are named.</p>")
        XCTAssertTrue(prose.contains("Malmø"), prose)
        XCTAssertTrue(prose.contains("Oʻahu"), prose)
    }

    // MARK: - Final review follow-ups

    func testRelativeThatAfterAdjectiveAndNounIsTheUsersSubject() {
        let f = topicFocus("Golden Gate Bridge")
        for q in ["tell me about the scottish scientist that discovered penicillin",
                  "what was the name of the steel bridge that collapsed in Minneapolis",
                  "tell me about a big war that started in 1914"] {
            XCTAssertNotEqual(ReferenceResolver.resolve(q, focus: f).boundEntity?.name,
                              "Golden Gate Bridge", q)
        }
        for q in ["when did the british take that city", "why did the french abandon that fort"] {
            XCTAssertEqual(ReferenceResolver.resolve(q, focus: f).boundEntity?.name,
                           "Golden Gate Bridge", q)
        }
    }

    func testOrdinaryNearbySearchesAreNavigational() {
        for q in ["pizza nearby", "atm nearby", "starbucks nearby", "parking nearby",
                  "things to do nearby", "places to eat nearby", "find a pharmacy close to me",
                  "show me pizza places nearby", "ev chargers nearby"] {
            XCTAssertEqual(QueryComplexity.classify(q), .navigational, q)
        }
        for q in ["which galaxies are nearby", "is the andromeda galaxy nearby", "who is close to me"] {
            XCTAssertNotEqual(QueryComplexity.classify(q), .navigational, q)
        }
    }

    func testTakeMeThereWithANewerTopicDoesNotRouteToAnOlderPlace() {
        var f = ConversationFocus()
        f.beginUserTurn(); f.remember(FocusEntity(name: "Starbucks", kind: .place, lat: 37.4, lon: -122.1))
        f.beginUserTurn(); f.remember(FocusEntity(name: "Eiffel Tower", kind: .topic))
        f.beginUserTurn()
        for q in ["take me there", "how do i get there", "navigate there"] {
            XCTAssertNotEqual(IntentRouter.classify(q, currentLocation: here, focus: f)?.args["destination"],
                              .string("Starbucks"), q)
        }
    }

    func testOfflineExistentialSearchIgnoresAnOlderPlaceUnderANewTopic() {
        var f = ConversationFocus()
        f.beginUserTurn(); f.remember(FocusEntity(name: "Starbucks", kind: .place, lat: 37.4, lon: -122.1))
        f.beginUserTurn(); f.remember(FocusEntity(name: "Eiffel Tower", kind: .topic))
        f.beginUserTurn()
        XCTAssertNil(IntentRouter.classify("is there a cafe nearby?", currentLocation: nil, focus: f))
    }

    func testQuestionWrappersAroundNonCategoriesAreNotPlaceKinds() {
        for q in ["what about the weather near me", "how about the news near me", "where is my car near me",
                  "are there any bears around", "is there anyone around"] {
            XCTAssertNotEqual(IntentRouter.classify(q, currentLocation: here)?.toolName, "near_places", q)
        }
    }

    func testDifferentDisambiguatorsAreDifferentEntities() {
        XCTAssertTrue(FocusEntity.sameEntityName("King's Chapel", "King's Chapel (Boston)"))
        XCTAssertFalse(FocusEntity.sameEntityName("Mercury (planet)", "Mercury (element)"))
        XCTAssertFalse(FocusEntity.sameEntityName("Springfield, Illinois", "Springfield, Massachusetts"))
    }
}
