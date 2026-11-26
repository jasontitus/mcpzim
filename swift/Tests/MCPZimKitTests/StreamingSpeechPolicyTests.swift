// SPDX-License-Identifier: MIT

import XCTest
@testable import MCPZimKit

final class StreamingSpeechPolicyTests: XCTestCase {
    func testAppendedReplyContinuesAfterSpokenText() {
        XCTAssertEqual(StreamingSpeechPolicy.resumeOffset(
            dispatched: "", current: "Anything."), 0)
        XCTAssertEqual(StreamingSpeechPolicy.resumeOffset(
            dispatched: "Paris is the capital. ",
            current: "Paris is the capital. It sits on the Seine."), 22)
    }

    func testReplacedPreambleRestartsAtTheNewText() {
        // Narrate pass-through: the spoken preamble is swapped for the article.
        let article = "La Révolution française est une période de bouleversements."
        XCTAssertEqual(StreamingSpeechPolicy.resumeOffset(
            dispatched: "Let me read that.", current: article), 0)
        XCTAssertEqual(StreamingSpeechPolicy.resumeOffset(
            dispatched: "Let me read the article about the Revolution for you. ",
            current: article), 0)
        // A replacement that keeps the spoken opening resumes after it.
        XCTAssertEqual(StreamingSpeechPolicy.resumeOffset(
            dispatched: "Here it is. Let me check the archive first, one moment please.",
            current: "Here it is. The Revolution began in 1789."), 12)
    }

    func testSmallRewritesOfSpokenTextDoNotRepeatIt() {
        // Markdown closing or a scrub rewrites a few spoken characters.
        let spoken = "The Grand Duchy of Lithuania was a sovereign state in northeastern Europe **that"
        let rewritten = "The Grand Duchy of Lithuania was a sovereign state in northeastern Europe that existed."
        XCTAssertEqual(StreamingSpeechPolicy.resumeOffset(dispatched: spoken, current: rewritten),
                       spoken.count)
        // Never past the end of a shorter current text.
        XCTAssertEqual(StreamingSpeechPolicy.resumeOffset(
            dispatched: "The war ended in 1945 after six long years.",
            current: "The war ended in 1945 after six long"), 36)
    }

    func testLongParagraphCannotBypassSupertonicCap() {
        let paragraph = String(repeating: "historical detail ", count: 39)
        let text = paragraph + "\n\nHe ruled the empire.\n\nYou can ask a follow-up."
        for generating in [false, true] {
            var remaining = text
            var consumed = ""
            while !remaining.isEmpty {
                guard let prefix = StreamingSpeechPolicy.takeSpeakablePrefix(
                    remaining, generating: generating, allowEarlyClause: true,
                    minimumClause: 56, maximumClause: 94) else {
                    // An unfinished short tail waits for generation to end.
                    XCTAssertTrue(generating)
                    break
                }
                XCTAssertLessThanOrEqual(prefix.text.count, 94)
                XCTAssertGreaterThan(prefix.consumedCharacters, 0)
                consumed += String(remaining.prefix(prefix.consumedCharacters))
                remaining = String(remaining.dropFirst(prefix.consumedCharacters))
            }
            XCTAssertEqual(consumed + remaining, text)
            if !generating { XCTAssertTrue(remaining.isEmpty) }
        }
    }

    func testCompleteSentenceStartsBeforeLaterText() {
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            "The first sentence is ready. The second is still growing",
            generating: true,
            allowEarlyClause: true)
        XCTAssertEqual(result?.text, "The first sentence is ready.")
        XCTAssertEqual(result?.boundary, .sentence)
        XCTAssertEqual(result?.consumedCharacters,
                       "The first sentence is ready.".count)
    }

    func testEarlyClauseStartsLongSentence() {
        let first = String(repeating: "word ", count: 14) + ","
        let text = first + " and the answer continues with more detail"
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            text, generating: true, allowEarlyClause: true)
        XCTAssertEqual(result?.text, first)
        XCTAssertEqual(result?.boundary, .clause)
    }

    func testShortCommaDoesNotCreateTinyUtterance() {
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            "Putin, a Russian politician whose career continued",
            generating: true,
            allowEarlyClause: true)
        XCTAssertNil(result)
    }

    func testAbbreviationDoesNotCreateFalseSentence() {
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            "Dr. Vladimir Putin served in the intelligence service",
            generating: true,
            allowEarlyClause: true)
        XCTAssertNil(result)

        let initial = StreamingSpeechPolicy.takeSpeakablePrefix(
            "V. Putin served in the intelligence service",
            generating: true,
            allowEarlyClause: true)
        XCTAssertNil(initial)
    }

    func testSoftWrapBoundsUnpunctuatedProse() {
        let text = String(repeating: "generated prose keeps growing ", count: 10)
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            text, generating: true, allowEarlyClause: true,
            minimumClause: 64, maximumClause: 160)
        XCTAssertEqual(result?.boundary, .softWrap)
        XCTAssertGreaterThanOrEqual(result?.consumedCharacters ?? 0, 64)
        XCTAssertLessThanOrEqual(result?.consumedCharacters ?? .max, 160)
    }

    func testPressureCanDisableOnlyEagerOverlap() {
        XCTAssertFalse(StreamingSpeechPolicy.allowsEagerSynthesis(
            availableMemoryMB: 3_100, estimatedTTSMemoryMB: 2_800))
        XCTAssertTrue(StreamingSpeechPolicy.allowsEagerSynthesis(
            availableMemoryMB: 3_200, estimatedTTSMemoryMB: 2_800))
        XCTAssertTrue(StreamingSpeechPolicy.allowsEagerSynthesis(
            availableMemoryMB: 0, estimatedTTSMemoryMB: 2_800))
    }

    func testThermalPressureDoesNotReplaceLowMemoryANEVoice() {
        XCTAssertFalse(StreamingSpeechPolicy.requiresLightweightVoiceFallback(
            availableMemoryMB: 2_300,
            estimatedTTSMemoryMB: 96,
            thermallyConstrained: true))
    }

    func testHeavyMLXVoiceFallsBackUnderThermalOrMemoryPressure() {
        XCTAssertTrue(StreamingSpeechPolicy.requiresLightweightVoiceFallback(
            availableMemoryMB: 5_000,
            estimatedTTSMemoryMB: 2_800,
            thermallyConstrained: true))
        XCTAssertTrue(StreamingSpeechPolicy.requiresLightweightVoiceFallback(
            availableMemoryMB: 3_100,
            estimatedTTSMemoryMB: 2_800,
            thermallyConstrained: false))
        XCTAssertFalse(StreamingSpeechPolicy.requiresLightweightVoiceFallback(
            availableMemoryMB: 3_600,
            estimatedTTSMemoryMB: 2_800,
            thermallyConstrained: false))
    }

    func testCompletedGenerationFlushesWholeTail() {
        let text = "A final fragment without punctuation"
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            text, generating: false, allowEarlyClause: false)
        XCTAssertEqual(result?.text, text)
        XCTAssertEqual(result?.consumedCharacters, text.count)
        XCTAssertEqual(result?.boundary, .final)
    }

    func testParagraphOfferGetsItsOwnProsodyWindow() {
        let answer = "His ideas influenced global revolutions and political thought."
        let offer = "Want to hear about revolutionary socialism or class struggle?"
        let text = answer + "\n\n" + offer
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            text, generating: false, allowEarlyClause: true,
            minimumClause: 180, maximumClause: 360)

        XCTAssertEqual(result?.text, answer)
        XCTAssertEqual(result?.consumedCharacters, answer.count + 2)
        XCTAssertEqual(result?.boundary, .sentence)
        XCTAssertEqual(
            String(text.dropFirst(result?.consumedCharacters ?? 0)),
            offer)
    }

    func testCompletedSentencesInSameParagraphKeepLongWindow() {
        let text = "The first sentence is complete. The second stays in the same paragraph."
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            text, generating: false, allowEarlyClause: true,
            minimumClause: 180, maximumClause: 360)

        XCTAssertEqual(result?.text, text)
        XCTAssertEqual(result?.consumedCharacters, text.count)
        XCTAssertEqual(result?.boundary, .final)
    }

    func testLongSentenceHonorsBackendCharacterCap() {
        let text = "Doctor Vladimir Putin attended Leningrad State University before beginning a long career in government service."
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            text, generating: true, allowEarlyClause: true,
            minimumClause: 40, maximumClause: 68)
        XCTAssertEqual(result?.boundary, .softWrap)
        XCTAssertLessThanOrEqual(result?.consumedCharacters ?? .max, 68)
        XCTAssertFalse(result?.text.hasSuffix(".") ?? true)
    }

    func testCompletedLongTailDrainsInBoundedChunks() {
        let text = String(repeating: "unpunctuated historical detail ", count: 8)
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            text, generating: false, allowEarlyClause: true,
            minimumClause: 40, maximumClause: 68)
        XCTAssertEqual(result?.boundary, .softWrap)
        XCTAssertGreaterThan(result?.consumedCharacters ?? 0, 0)
        XCTAssertLessThanOrEqual(result?.consumedCharacters ?? .max, 68)
        XCTAssertLessThan(result?.consumedCharacters ?? .max, text.count)
    }

    func testSingleLongTokenStillHonorsBackendCharacterCap() {
        let text = String(repeating: "x", count: 100)
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            text, generating: false, allowEarlyClause: true,
            minimumClause: 40, maximumClause: 68)
        XCTAssertEqual(result?.boundary, .softWrap)
        XCTAssertEqual(result?.consumedCharacters, 68)
    }

    func testWashingtonExcerptUsesValidatedSupertonicWindow() {
        var remaining = "George Washington (February 22, 1732 – December 14, 1799) was a Founding Father and the first president of the United States, serving from 1789 to 1797. As commander of the Continental Army, he led Patriot forces to victory in the American Revolutionary War against the British Empire."
        var chunks: [StreamingSpeechPrefix] = []
        while !remaining.isEmpty {
            guard let prefix = StreamingSpeechPolicy.takeSpeakablePrefix(
                remaining, generating: false, allowEarlyClause: true,
                minimumClause: 56, maximumClause: 94)
            else {
                XCTFail("Expected a bounded prefix for the remaining excerpt")
                return
            }
            chunks.append(prefix)
            remaining = String(remaining.dropFirst(prefix.consumedCharacters))
        }

        XCTAssertTrue(chunks.count >= 4)
        XCTAssertTrue(chunks.allSatisfy { $0.text.trimmingCharacters(in: .whitespacesAndNewlines).count <= 94 })
        XCTAssertEqual(chunks.map(\.text).joined(),
                       "George Washington (February 22, 1732 – December 14, 1799) was a Founding Father and the first president of the United States, serving from 1789 to 1797. As commander of the Continental Army, he led Patriot forces to victory in the American Revolutionary War against the British Empire.")
    }

    func testLongKokoroWindowKeepsCompleteSentenceTogether() {
        let sentence = "George Washington was a Founding Father and the first president of the United States, serving from 1789 to 1797."
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            sentence + " More text is still being generated",
            generating: true,
            allowEarlyClause: true,
            minimumClause: 180,
            maximumClause: 360)

        XCTAssertEqual(result?.text, sentence)
        XCTAssertEqual(result?.boundary, .sentence)
    }

    func testLongKokoroWindowIgnoresEarlyMidSentenceComma() {
        let early = String(repeating: "word ", count: 22) + ","
        let later = String(repeating: "detail ", count: 12) + ","
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(
            early + " " + later + " and the sentence is still growing",
            generating: true,
            allowEarlyClause: true,
            minimumClause: 180,
            maximumClause: 360)

        XCTAssertEqual(result?.text, early + " " + later)
        XCTAssertEqual(result?.boundary, .clause)
        XCTAssertGreaterThan(result?.consumedCharacters ?? 0, early.count)
    }
    func testForcedWrapPrefersEarlierNaturalClause() {
        let text = "As commander of the Continental Army, he led Patriot forces to victory in the American Revolutionary War against the British Empire."
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(text, generating: false,
            allowEarlyClause: true, minimumClause: 56, maximumClause: 94)
        XCTAssertEqual(result?.text, "As commander of the Continental Army,")
        XCTAssertEqual(result?.boundary, .clause)
        XCTAssertEqual(String(text.dropFirst(result!.consumedCharacters)),
                       " he led Patriot forces to victory in the American Revolutionary War against the British Empire.")
    }

    func testForcedWrapKeepsParentheticalDateTogether() {
        let text = "George Washington (February 22, 1732 – December 14, 1799) was a Founding Father and the first president of the United States, serving from 1789 to 1797."
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(text, generating: false,
            allowEarlyClause: true, minimumClause: 56, maximumClause: 94)
        XCTAssertEqual(result?.text, "George Washington (February 22, 1732 – December 14, 1799)")
        XCTAssertEqual(result?.boundary, .clause)
    }

    func testEarlierClauseDoesNotForcePrematureStreamingChunk() {
        let text = "As commander of the Continental Army, he led Patriot forces"
        XCTAssertNil(StreamingSpeechPolicy.takeSpeakablePrefix(text, generating: true,
            allowEarlyClause: true, minimumClause: 56, maximumClause: 94))
    }

    func testLeadingSpaceDoesNotSplitFinalPhraseAtInputLimit() {
        let text = " he led Patriot forces to victory in the American Revolutionary War against the British Empire."
        let result = StreamingSpeechPolicy.takeSpeakablePrefix(text, generating: false,
            allowEarlyClause: true, minimumClause: 56, maximumClause: 94)
        XCTAssertEqual(result?.text, text)
        XCTAssertEqual(result?.consumedCharacters, text.count)
        XCTAssertEqual(result?.boundary, .final)
        XCTAssertEqual(text.trimmingCharacters(in: .whitespacesAndNewlines).count, 94)
    }

    func testListMarkersAndDateAbbreviationsAreNotSentences() {
        // "Options:\n1." used to be emitted as a sentence on its own.
        let list = StreamingSpeechPolicy.takeSpeakablePrefix(
            "Options:\n1. Paris is the capital and largest city of France by far",
            generating: true, allowEarlyClause: false)
        XCTAssertNil(list)
        for text in [
            "The bridge (c. 1500 or later) was rebuilt",
            "The bridge was built ca. 1500 and later rebuilt",
            "Sappho (fl. 600) wrote lyric poetry",
            "Rome fell in 476 A.D. and the west fragmented",
        ] {
            XCTAssertNil(StreamingSpeechPolicy.takeSpeakablePrefix(
                text, generating: true, allowEarlyClause: false), text)
        }
        // A real sentence ending in a number still ends the sentence.
        let year = StreamingSpeechPolicy.takeSpeakablePrefix(
            "He died in 1821. Later historians disagreed",
            generating: true, allowEarlyClause: false)
        XCTAssertEqual(year?.text, "He died in 1821.")
        // A two-digit number ending a mid-line sentence is not a list marker.
        let count = StreamingSpeechPolicy.takeSpeakablePrefix(
            "The team scored 12. Then the season ended",
            generating: true, allowEarlyClause: false)
        XCTAssertEqual(count?.text, "The team scored 12.")
    }
}
