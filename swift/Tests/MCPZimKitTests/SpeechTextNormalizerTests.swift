// SPDX-License-Identifier: MIT
//
// Every SpeechTextNormalizer rule is pinned with at least one positive case
// and the false positives it must leave alone. Expected strings are the
// text handed to the engine, not phonemes: Kokoro/Misaki then expands the
// remaining digits, Supertonic reads them as characters.

import XCTest
@testable import MCPZimKit

final class SpeechTextNormalizerTests: XCTestCase {
    private func kokoro(_ s: String) -> String { SpeechTextNormalizer.normalize(s, for: .kokoro) }
    private func supertonic(_ s: String) -> String { SpeechTextNormalizer.normalize(s, for: .supertonic) }
    private func system(_ s: String) -> String { SpeechTextNormalizer.normalize(s, for: .system) }

    // MARK: Existing Kokoro behaviour (moved from KokoroTTSService.prepForTTS)

    func testHonorificAndSaintRemainConversational() {
        XCTAssertEqual(kokoro("Dr. Vladimir Putin once worked in St. Petersburg."),
                       "Dr. Vladimir Putin once worked in St. Petersburg.")
    }

    func testRouteStepStillExpandsForKokoro() {
        XCTAssertEqual(
            kokoro("Continue on Hamilton Dr. for 0.2 mi, then turn onto Main St."),
            "Continue on Hamilton Drive for 0 point 2 miles, then turn onto Main Street")
        XCTAssertEqual(kokoro("Hamilton Ave for 0.20 km (~0.5 min)"),
                       "Hamilton Ave for 0 point 20 kilometres, about 0 point 5 minutes")
        XCTAssertEqual(kokoro("(unnamed road) for 1 km"), "an unnamed road for 1 kilometre")
    }

    // MARK: Bug 1 — route abbreviations were unbounded substring replaces

    func testRouteAbbreviationsOnlyExpandBeforeRouteNumbers() {
        XCTAssertEqual(kokoro("Take US 101 then CA 82 and I-280."),
                       "Take U.S. Route 101 then California State Route 82 and Interstate 280.")
        XCTAssertEqual(kokoro("Merge onto SR 17 via Hwy 1."),
                       "Merge onto State Route 17 via Highway 1.")
        XCTAssertEqual(supertonic("CA-1 for 3 km"), "California State Route 1 for 3 kilometres")
    }

    func testRouteAbbreviationsDoNotHitProse() {
        XCTAssertEqual(kokoro("the US Senate voted"), "the US Senate voted")
        XCTAssertEqual(kokoro("World War I-era rifles"), "World War One era rifles")
        XCTAssertEqual(kokoro("CA is a state; the US 2020 election"), "CA is a state; the US 2020 election")
        XCTAssertEqual(kokoro("CAMERA and USA"), "CAMERA and USA")
        XCTAssertEqual(kokoro("Napl. Avenue"), "Napl. Avenue")
    }

    // MARK: Bug 3 — Misaki overrides survive the paren rewrite

    func testMisakiOverrideSyntaxSurvivesForKokoro() {
        XCTAssertEqual(kokoro("[Kokoro](/kˈOkəɹO/) reads (quietly) well."),
                       "[Kokoro](/kˈOkəɹO/) reads, quietly well.")
        XCTAssertEqual(kokoro("a [record](-1) high"), "a [record](-1) high")
    }

    func testMisakiOverrideBecomesPlainWordForOtherEngines() {
        XCTAssertEqual(supertonic("[Kokoro](/kˈOkəɹO/) speaks."), "Kokoro speaks.")
        XCTAssertEqual(system("[Kokoro](/kˈOkəɹO/) speaks."), "Kokoro speaks.")
    }

    // MARK: Bug 2 — markdown and links for every engine

    func testStreamedChunkStartingWithNumberKeepsIt() {
        // Chunks are normalized one at a time; "…was Apollo" + "11. It landed"
        // must not lose the 11 as if it were a list marker.
        for chunk in ["11. It landed in July.", "2) the second stage fired."] {
            XCTAssertEqual(system(chunk), chunk)
            XCTAssertEqual(supertonic(chunk).prefix(2), chunk.prefix(2), chunk)
        }
    }

    func testMarkdownIsStrippedForEveryProfile() {
        let input = "## Early life\n- **Born** in *Ulm*\n- Studied `physics`\n1. First\n2) Second\n> Quote"
        let expected = "Early life.\nBorn in Ulm\nStudied physics\nFirst\nSecond\nQuote"
        XCTAssertEqual(system(input), expected)
        XCTAssertEqual(supertonic(input), expected)
        XCTAssertEqual(kokoro(input), expected)
    }

    func testLinksKeepTextAndURLsBecomeHosts() {
        XCTAssertEqual(system("See [the article](https://en.wikipedia.org/wiki/Ulm \"Ulm\")."),
                       "See the article.")
        XCTAssertEqual(supertonic("Visit https://www.nasa.gov/missions/apollo, then rest."),
                       "Visit nasa dot gov, then rest.")
        XCTAssertEqual(system("Visit <https://www.nasa.gov/x>."), "Visit nasa.gov.")
        XCTAssertEqual(supertonic("![a map](./map.png) Done"), "a map Done")
    }

    func testMarkdownFalsePositives() {
        // Multiplication, snake_case, a year at line start, a negative number.
        XCTAssertEqual(system("5 * 3 = 15"), "5 * 3 = 15")
        XCTAssertEqual(system("call snake_case_name now"), "call snake_case_name now")
        XCTAssertEqual(system("1945. The war ended."), "1945. The war ended.")
        XCTAssertEqual(system("-5 degrees"), "-5 degrees")
        XCTAssertEqual(system("#1 hit single"), "#1 hit single")
        // An orphaned marker from a chunk split is still removed.
        XCTAssertEqual(system("**Paris is"), "Paris is")
    }

    func testTablesAndRulesAndCitations() {
        XCTAssertEqual(system("| City | Pop |\n|---|---|\n| Ulm | 126,000 |"),
                       "City, Pop\nUlm, 126,000")
        XCTAssertEqual(system("Text.\n---\nMore[12] text[citation needed]."), "Text.\nMore text.")
    }

    func testSystemProfileIsLanguageNeutral() {
        // French prose read by a French system voice must not get English
        // words injected ("circa", "to", "B C", "kilometres").
        let french = "Né c. 1500 à Ulm (1500–1550), 500 av. J.-C., 12 km, Henri IV."
        XCTAssertEqual(system(french), french)
    }

    // MARK: Currency magnitudes (ported from kiwix-tauri normalize_currency)

    func testCurrencyMagnitudes() {
        XCTAssertEqual(kokoro("$500 million"), "500 million dollars")
        XCTAssertEqual(kokoro("$1.5bn deal"), "1 point 5 billion dollars deal")
        XCTAssertEqual(supertonic("$1.5bn deal"), "1.5 billion dollars deal")
        XCTAssertEqual(supertonic("$5 m budget"), "5 million dollars budget")
        XCTAssertEqual(supertonic("£2.5 billion and €300 million"),
                       "2.5 billion pounds and 300 million euros")
        XCTAssertEqual(supertonic("US$40 million"), "40 million U.S. dollars")
        XCTAssertEqual(supertonic("$2 trillion"), "2 trillion dollars")
        XCTAssertEqual(supertonic("$5k prize"), "5 thousand dollars prize")
    }

    func testCurrencyWithoutMagnitudeIsLeftForTheEngine() {
        XCTAssertEqual(kokoro("costs $2,000"), "costs $2,000")
        // Misaki reads "$2.50" as dollars and cents only if the dot survives.
        XCTAssertEqual(kokoro("costs $2.50"), "costs $2.50")
        XCTAssertEqual(supertonic("$5 km"), "$5 kilometres")
        XCTAssertEqual(supertonic("$5 mi"), "$5 miles")
    }

    // MARK: Roman numerals

    func testRegnalOrdinals() {
        XCTAssertEqual(supertonic("Henry VIII married six times."), "Henry the Eighth married six times.")
        XCTAssertEqual(supertonic("Queen Elizabeth II"), "Queen Elizabeth the Second")
        XCTAssertEqual(supertonic("Louis XIV built Versailles"), "Louis the Fourteenth built Versailles")
        XCTAssertEqual(supertonic("Pope John Paul II"), "Pope John Paul the Second")
        XCTAssertEqual(supertonic("Henry VIII's wives"), "Henry the Eighth's wives")
        XCTAssertEqual(supertonic("Charles I was executed"), "Charles the First was executed")
        XCTAssertEqual(supertonic("Henry V, Part 1"), "Henry the Fifth, Part 1")
        XCTAssertEqual(supertonic("Pope Leo XIV"), "Pope Leo the Fourteenth")
        XCTAssertEqual(supertonic("Louis XVIII"), "Louis the Eighteenth")
    }

    func testCardinalNumerals() {
        XCTAssertEqual(supertonic("World War I and World War II"), "World War One and World War Two")
        XCTAssertEqual(supertonic("Type II diabetes"), "Type Two diabetes")
        XCTAssertEqual(supertonic("Chapter XIV"), "Chapter Fourteen")
        XCTAssertEqual(supertonic("Part IV"), "Part Four")
        XCTAssertEqual(supertonic("Super Bowl LV"), "Super Bowl Fifty-Five")
        XCTAssertEqual(supertonic("the Saturn V rocket"), "the Saturn Five rocket")
        XCTAssertEqual(supertonic("Final Fantasy VII"), "Final Fantasy Seven")
        XCTAssertEqual(supertonic("Iron II oxide"), "Iron Two oxide")
        // Kokoro's hyphen collapse applies after: "Fifty Five".
        XCTAssertEqual(kokoro("Super Bowl LV"), "Super Bowl Fifty Five")
    }

    func testRomanNumeralFalsePositives() {
        for untouched in [
            "Then I went home.", "I think so.", "Washington DC", "MD 20814", "an LCD screen",
            "Send your CV", "Detroit, MI", "the MIX tape", "CIVIL WAR", "An IV drip",
            "an IV drip", "Vitamin C", "V. S. Naipaul wrote", "Malcolm X spoke", "Size XL",
            "Hello I am here", "Model X", "the X Factor", "Version 2", "IIII", "Henry VV",
        ] {
            XCTAssertEqual(supertonic(untouched), untouched, untouched)
        }
    }

    func testRomanValueParserIsStrict() {
        XCTAssertEqual(SpeechTextNormalizer.romanValue("XIV"), 14)
        XCTAssertEqual(SpeechTextNormalizer.romanValue("LXXXIX"), 89)
        XCTAssertEqual(SpeechTextNormalizer.romanValue("XL"), 40)
        for bad in ["IIII", "VV", "IL", "XXL", "VX", "LL", ""] {
            XCTAssertNil(SpeechTextNormalizer.romanValue(bad), bad)
        }
        XCTAssertEqual(SpeechTextNormalizer.ordinalWords(23), "Twenty-Third")
        XCTAssertEqual(SpeechTextNormalizer.cardinalWords(40), "Forty")
    }

    // MARK: Ranges

    func testYearAndNumberRanges() {
        XCTAssertEqual(supertonic("1914–1918"), "1914 to 1918")
        XCTAssertEqual(supertonic("in 1914-18"), "in 1914 to 18")
        XCTAssertEqual(supertonic("Napoleon (1769–1821) was"), "Napoleon (1769 to 1821) was")
        XCTAssertEqual(kokoro("Napoleon (1769–1821) was"), "Napoleon, 1769 to 1821 was")
        XCTAssertEqual(supertonic("c. 1500–1550"), "circa 1500 to 1550")
        XCTAssertEqual(supertonic("2024-2025 season"), "2024 to 2025 season")
        XCTAssertEqual(supertonic("pages 10 – 20"), "pages 10 to 20")
        XCTAssertEqual(supertonic("1,000–2,000 people"), "1,000 to 2,000 people")
        XCTAssertEqual(supertonic("won 3–2"), "won 3 to 2")
        XCTAssertEqual(supertonic("5–10km"), "5 to 10 kilometres")
        XCTAssertEqual(supertonic("500–400 BC"), "500 to 400 B C")
    }

    func testRangeFalsePositives() {
        for untouched in [
            "call 555-1234", "on 2024-05-01", "ISBN 978-0-14-044913-6", "in 1998-02",
            "(650) 555-1234", "Boeing 747-400", "1-800-555-1234", "x-1",
        ] {
            XCTAssertEqual(supertonic(untouched), untouched, untouched)
        }
    }

    // MARK: Circa and biographical abbreviations

    func testCirca() {
        XCTAssertEqual(supertonic("built c. 1500"), "built circa 1500")
        XCTAssertEqual(supertonic("built ca. 1500"), "built circa 1500")
        XCTAssertEqual(supertonic("built c.1500"), "built circa 1500")
        XCTAssertEqual(supertonic("(c. 1500)"), "(circa 1500)")
        XCTAssertEqual(supertonic("Sappho (fl. 600 BC)"), "Sappho (flourished 600 B C)")
        XCTAssertEqual(supertonic("Smith (b. 1950)"), "Smith (born 1950)")
        XCTAssertEqual(supertonic("Jones (d. 1820)"), "Jones (died 1820)")
    }

    func testCircaFalsePositives() {
        for untouched in [
            "Washington, D.C. 1990 was", "a.k.a. Bob", "apples, etc. 5 more", "Vitamin C. 1500 mg",
            "abc. 1500", "c. elegans",
        ] {
            XCTAssertEqual(supertonic(untouched), untouched, untouched)
        }
    }

    // MARK: Eras

    func testEras() {
        XCTAssertEqual(supertonic("in 500 BC"), "in 500 B C")
        XCTAssertEqual(supertonic("in 500 BCE"), "in 500 B C E")
        XCTAssertEqual(supertonic("AD 79 eruption"), "A D 79 eruption")
        XCTAssertEqual(supertonic("79 AD eruption"), "79 A D eruption")
        XCTAssertEqual(supertonic("in 1066 CE"), "in 1066 C E")
        XCTAssertEqual(supertonic("in 44 B.C. Caesar died"), "in 44 B C. Caesar died")
        XCTAssertEqual(supertonic("in 44 B.C. in Rome"), "in 44 B C in Rome")
        XCTAssertEqual(supertonic("ended in 44 B.C."), "ended in 44 B C.")
        XCTAssertEqual(supertonic("A.D. 79"), "A D 79")
    }

    func testEraFalsePositives() {
        for untouched in [
            "an ad campaign", "AD converter", "the CE mark", "5 CEOs", "BC Hydro",
            "British Columbia, BC", "the ADHD study",
        ] {
            XCTAssertEqual(supertonic(untouched), untouched, untouched)
        }
    }

    // MARK: Units and symbols

    func testUnitsAndSymbols() {
        XCTAssertEqual(supertonic("It was 25 °C (77 °F)."),
                       "It was 25 degrees Celsius (77 degrees Fahrenheit).")
        XCTAssertEqual(supertonic("a 45° angle and 1° more"), "a 45 degrees angle and 1 degree more")
        XCTAssertEqual(supertonic("covers 357,022 km² (137,847 sq mi)"),
                       "covers 357,022 square kilometres (137,847 square miles)")
        XCTAssertEqual(supertonic("a 120 m² flat"), "a 120 square metres flat")
        XCTAssertEqual(supertonic("at 100 km/h or 62 mph"),
                       "at 100 kilometres per hour or 62 miles per hour")
        XCTAssertEqual(supertonic("5 ± 0.2"), "5 plus or minus 0.2")
        XCTAssertEqual(supertonic("3 × 4"), "3 times 4")
        XCTAssertEqual(supertonic("≈ 40%"), "about 40 percent")
        XCTAssertEqual(supertonic("~5 min"), "about 5 minutes")
        XCTAssertEqual(supertonic("1 ft and 6 ft"), "1 foot and 6 feet")
        XCTAssertEqual(supertonic("a 5 m tall statue"), "a 5 metres tall statue")
        XCTAssertEqual(supertonic("2.4 GHz and 50 Hz, 3 MW"), "2.4 gigahertz and 50 hertz, 3 megawatts")
        XCTAssertEqual(supertonic("E = mc² and x³"), "E = mc squared and x cubed")
    }

    func testUnitFalsePositives() {
        for untouched in [
            "the 1990s M", "In 1990 M. Smith", "mission to Minnesota", "the 3M company",
            "10 kWh battery", "Formula E", "the m in summer", "H2O",
        ] {
            XCTAssertEqual(supertonic(untouched), untouched, untouched)
        }
    }

    // MARK: Kokoro-only decimal handling

    func testKokoroDecimalRewriteAvoidsVersionsTimesAndCurrency() {
        XCTAssertEqual(kokoro("22.4 miles"), "22 point 4 miles")
        XCTAssertEqual(kokoro("iOS 17.2.1 shipped"), "iOS 17 point 2 point 1 shipped")
        XCTAssertEqual(kokoro("at 10.30 am"), "at 10 30 am")
        XCTAssertEqual(kokoro("1.5 million people"), "1 point 5 million people")
        XCTAssertEqual(kokoro("£2.50 each"), "£2.50 each")
        // Supertonic keeps digits as written.
        XCTAssertEqual(supertonic("22.4 miles at 10.30 am"), "22.4 miles at 10.30 am")
    }

    func testKokoroHyphenCollapseKeepsNumericDashes() {
        XCTAssertEqual(kokoro("deep-dish pizza"), "deep dish pizza")
        XCTAssertEqual(kokoro("-5 below"), "-5 below")
    }
}
