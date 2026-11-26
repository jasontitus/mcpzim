// SPDX-License-Identifier: MIT
//
// Article HTML → speakable prose, against REAL maxi-format Wikipedia HTML
// plus hand fixtures for the widget classes the maxi builds rarely ship.
//
// Fixtures in ../Fixtures/ArticleHTML/ are verbatim article bodies from
// wikipedia_en_physics_maxi_2026-07.zim (Wikipedia, CC BY-SA 4.0). They
// were extracted with python-libzim (zimdump on this Mac links a missing
// libxapian):
//
//   python3 -I -c "from libzim.reader import Archive; import sys; \
//     a = Archive(sys.argv[1]); \
//     open(sys.argv[2] + '.html', 'wb').write(bytes(a.get_entry_by_path(sys.argv[2]).get_item().content))" \
//     ~/Downloads/wikipedia_en_physics_maxi_2026-07.zim Cloud_chamber
//
// Chosen because together they carry a sidebar, infobox, picture gallery
// (both as a `<ul class="gallery">` and as a "Gallery" section), sister
// project box, authority-control navbox, `<sup class="reference">`
// citations, hidden MathML, and English + French IPA in one lead.

import XCTest
@testable import MCPZimKit

final class ArticleSpeechExtractionTests: XCTestCase {

    private func fixture(_ name: String) throws -> String {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/ArticleHTML/\(name).html")
        return try String(contentsOf: url, encoding: .utf8)
    }

    private func allText(_ sections: [ArticleSection]) -> String {
        sections.map(\.text).joined(separator: "\n")
    }

    // MARK: Real maxi HTML

    func testCloudChamberDropsSidebarGalleryAndCitationMarkers() throws {
        let sections = ArticleSections.parse(html: try fixture("Cloud_chamber"))
        XCTAssertEqual(sections.map(\.title),
                       ["", "Invention", "Structure and operation", "Other particle detectors"])
        let text = allText(sections)
        XCTAssertTrue(sections[0].text.hasPrefix(
            "A cloud chamber , also known as a Wilson chamber , is a particle detector"))
        XCTAssertTrue(text.contains("Charles Thomson Rees Wilson (1869–1959)"))
        // Sidebar ("Antimatter" navigation), gallery captions, citations.
        XCTAssertFalse(text.contains("Antiprotonic helium"))
        XCTAssertFalse(text.contains("Homebrewed TEC"))
        XCTAssertFalse(text.contains("Example of watercooled"))
        XCTAssertNil(text.range(of: #"\[\s*\d+\s*\]"#, options: .regularExpression))
        // Citations were removed as elements, so the sentence stays whole.
        XCTAssertTrue(text.contains("containing a supersaturated vapor of water or alcohol."))
    }

    func testClarenceChantDropsSisterBoxAndAuthorityControl() throws {
        let sections = ArticleSections.parse(html: try fixture("Clarence_Chant"))
        XCTAssertEqual(sections.map(\.title),
                       ["", "Early life and education", "Career", "Awards and honors"])
        XCTAssertEqual(sections[0].text,
                       "Clarence Augustus Chant (May 31, 1865 – November 18, 1956) was a Canadian astronomer and physicist .")
        let text = allText(sections)
        for widget in ["Wikimedia Commons", "Authority control", "VIAF", "WorldCat", "ISNI"] {
            XCTAssertFalse(text.contains(widget), widget)
        }
        XCTAssertTrue(sections.last!.text.hasSuffix("The crater Chant on the Moon is named after him."))
    }

    func testClairautMathBecomesOneTeXRunAndDualIPALeavesNoResidue() throws {
        let sections = ArticleSections.parse(html: try fixture("Alexis_Clairaut"))
        XCTAssertTrue(sections[0].text.hasPrefix(
            "Alexis Claude Clairaut (13 May 1713 – 17 May 1765) was a French mathematician"),
            sections[0].text)
        let text = allText(sections)
        XCTAssertTrue(text.contains("the differential equation M(x,y) dx+N(x,y) dy=0 was exact"))
        XCTAssertFalse(text.contains("displaystyle"))
        // The hidden MathML copy used to strip to one glyph per line.
        let glyphLines = text.components(separatedBy: "\n").filter {
            let t = $0.trimmingCharacters(in: .whitespaces)
            return !t.isEmpty && t.count <= 2
        }
        XCTAssertEqual(glyphLines, [])
        // `<ul class="gallery">` captions inside the Publications section.
        XCTAssertFalse(text.contains("1743 copy of"))
        XCTAssertTrue(sections.contains { $0.title == "Publications" })
    }

    func testNarrationOfRealLeadIsSpeakableOnEveryEngine() throws {
        let sections = ArticleSections.parse(html: try fixture("Alexis_Clairaut"))
        let narration = ArticleHeuristics.formatForNarration(
            title: "Alexis Clairaut", sections: Array(sections.prefix(1)))
        let kokoro = SpeechTextNormalizer.normalize(narration, for: .kokoro)
        XCTAssertTrue(kokoro.contains(
            "Alexis Claude Clairaut, 13 May 1713 to 17 May 1765 was a French mathematician"), kokoro)
        let supertonic = SpeechTextNormalizer.normalize(narration, for: .supertonic)
        XCTAssertTrue(supertonic.contains("(13 May 1713 to 17 May 1765)"), supertonic)
        for spoken in [kokoro, supertonic] {
            XCTAssertNil(spoken.range(of: #"[\[\]{}\\ˈ]"#, options: .regularExpression), spoken)
        }
    }

    // MARK: Hand fixtures for each removal rule

    func testNonProseClassTokensRemoveAnyElementWithNesting() {
        let prose = "<p>Real prose.</p>"
        let widgets = [
            #"<div class="navbox"><div><div>Nav</div></div>leak</div>"#,
            #"<style class="navbox-styles">.x{}</style>"#,
            #"<table class="vertical-navbox"><tr><td>leak</td></tr></table>"#,
            #"<aside class="sidebar">leak</aside>"#,
            #"<div class="infobox">leak</div>"#,
            #"<table class="box-Unreferenced plainlinks metadata ambox ambox-content"><tr><td>This article needs citations</td></tr></table>"#,
            #"<div class="mbox-small">ok</div>"#,
            #"<table class="tmbox"><tr><td>leak</td></tr></table>"#,
            #"<div class="ombox"><div>leak</div></div>"#,
            #"<div class="cmbox">leak</div>"#, #"<div class="fmbox">leak</div>"#,
            #"<div class="imbox">leak</div>"#,
            #"<div class="portal"><ul><li>Physics portal</li></ul></div>"#,
            #"<div class="side-box sistersitebox">Wikimedia Commons has media</div>"#,
            #"<ul class="gallery mw-gallery-traditional"><li class="gallerybox"><div class="gallerytext">caption</div></li></ul>"#,
            #"<span class="mw-editsection">[edit]</span>"#,
            #"<div class="navbox authority-control">VIAF</div>"#,
            #"<div class="mw-authority-control">VIAF</div>"#,
            #"<span class="noprint">[citation needed]</span>"#,
            #"<div id="catlinks" class="catlinks">Categories</div>"#,
            #"<div class="reflist"><ol class="references"><li>Ref</li></ol></div>"#,
            #"<div class="mw-references-wrap"><ol><li>Ref</li></ol></div>"#,
            ##"<sup class="mw-ref reference"><a href="#c1"><span>[1]</span></a></sup>"##,
            #"<span class="mw-cite-backlink">^ a b</span>"#,
            #"<div class="rellink">Main article: X</div>"#,
            #"<div class="dablink">For other uses</div>"#,
            #"<p class="mw-empty-elt"></p>"#,
            #"<div id="toc" class="toc"><ul><li>1 History</li></ul></div>"#,
        ]
        for widget in widgets {
            let out = ArticleSections.stripHTML(widget + prose)
            if widget.contains("mbox-small") {
                // Token match, not substring: "mbox-small" is not "mbox".
                XCTAssertEqual(out, "ok\nReal prose.", widget)
            } else {
                XCTAssertEqual(out, "Real prose.", widget)
            }
        }
    }

    func testHiddenElementsAreRemoved() {
        for hidden in [
            #"<div hidden>secret</div>"#, #"<span hidden="">secret</span>"#,
            #"<span aria-hidden="true">secret</span>"#, #"<span aria-hidden=true>secret</span>"#,
            #"<span style="display:none">secret</span>"#,
            #"<div style="color:red; display: none ;">secret</div>"#,
        ] {
            XCTAssertEqual(ArticleSections.stripHTML("<p>Real \(hidden)prose.</p>"), "Real prose.", hidden)
        }
        // Lookalikes that are visible.
        for visible in [
            #"<span aria-hidden="false">shown</span>"#, #"<span data-hidden="1">shown</span>"#,
            #"<span class="mw-hidden-text">shown</span>"#, #"<span style="display:inline">shown</span>"#,
            // "hidden" inside a quoted value is a word, not the attribute.
            #"<a href="./The_Hidden_Persuaders" title="The Hidden Persuaders">shown</a>"#,
            #"<img alt="a hidden valley"><span title='kept hidden away'>shown</span>"#,
        ] {
            XCTAssertEqual(ArticleSections.stripHTML("<p>Real \(visible) prose.</p>"),
                           "Real shown prose.", visible)
        }
    }

    func testUnclosedSelectedElementCannotSwallowTheArticle() {
        let html = #"<p class="mw-empty-elt"><p>First.</p><p>Second.</p>"#
        XCTAssertEqual(ArticleSections.stripHTML(html), "First.\nSecond.")
    }

    func testCollapsibleContentIsKept() {
        // mw-collapsible alone wraps real content; only navbox/sidebar drop.
        let html = #"<div class="mw-collapsible"><p>Episode one summary.</p></div>"#
        XCTAssertEqual(ArticleSections.stripHTML(html), "Episode one summary.")
    }

    func testAreaUnitSuperscriptsSurviveTagStripping() {
        XCTAssertEqual(ArticleSections.stripHTML("<p>It covers 357,022 km<sup>2</sup> and 10<sup>2</sup> m.</p>"),
                       "It covers 357,022 km² and 10 2 m.")
    }

    func testBackMatterSections() {
        let html = """
        <p>Lead prose.</p>
        <h2>Works cited</h2><ul><li>Smith 2001.</li></ul>
        <h2>Notes and references</h2><ol><li>Note.</li></ol>
        <h2>Literature</h2><ul><li>Schmidt, Physik, 1990.</li></ul>
        <h2>Gallery</h2><ul><li>Caption</li></ul>
        """
        XCTAssertEqual(ArticleSections.parse(html: html).map(\.title), [""])
        // "Literature" with paragraphs is prose (country articles' culture).
        let prose = "<p>Lead.</p><h3>Literature</h3><p>French literature flourished in the 17th century.</p>"
        XCTAssertEqual(ArticleSections.parse(html: prose).map(\.title), ["", "Literature"])
    }
}
