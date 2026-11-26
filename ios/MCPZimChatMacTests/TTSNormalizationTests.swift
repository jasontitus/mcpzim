// SPDX-License-Identifier: MIT

import XCTest
import MCPZimKit
@testable import MCPZimChatMac

@MainActor
final class VisibleErrorLoggingTests: XCTestCase {
    func testDisplayedErrorsSurviveDismissalAndRepeatedOccurrences() {
        let session = ChatSession(autoLoadOnInit: false)
        let message = "Could not continue.\nPlease try again."
        session.lastError = message
        session.lastError = message // same outstanding alert is not a new event
        session.lastError = nil
        session.lastError = message // a later occurrence must still be logged
        session.lastError = nil
        session.libraryError = "Archive unavailable"
        session.libraryError = nil
        session.modelState = .failed("Model unavailable")
        session.modelState = .notLoaded
        let errors = session.debugEntries.filter { $0.category == "UIError" }
        XCTAssertEqual(errors.count, 4)
        XCTAssertEqual(errors.filter { $0.message.contains("Chat: " + message) }.count, 2)
        XCTAssertTrue(errors.contains { $0.message.contains("Library: Archive unavailable") })
        XCTAssertTrue(errors.contains { $0.message.contains("Model: Model unavailable") })
    }
}

final class TTSNormalizationTests: XCTestCase {
    func testHonorificAndSaintRemainConversational() {
        let normalized = KokoroTTSService.prepForTTS(
            "Dr. Vladimir Putin once worked in St. Petersburg."
        )

        XCTAssertEqual(
            normalized,
            "Dr. Vladimir Putin once worked in St. Petersburg."
        )
    }

    func testDriveAndStreetStillExpandInRouteContext() {
        let normalized = KokoroTTSService.prepForTTS(
            "Continue on Hamilton Dr. for 0.2 mi, then turn onto Main St."
        )

        XCTAssertEqual(
            normalized,
            "Continue on Hamilton Drive for 0 point 2 miles, then turn onto Main Street"
        )
    }
}

/// Each engine's single text entry point must run the shared normalizer
/// with its own profile. `speak`/`speakChunk` call exactly these functions:
/// Kokoro `speak`/`speakChunk`/warm-up/benchmark → `prepForTTS`; Supertonic
/// `speak` → `speakChunk` → `spokenText`; System `speakChunk` (protocol
/// default) → `speak` → `spokenText`.
final class EngineSpeechTextTests: XCTestCase {
    private let markdownAnswer = "## Reign\n- **Henry VIII** ruled c. 1509–1547 [1]; see [this](https://x.org/a)."

    func testKokoroEntryPointUsesKokoroProfile() {
        XCTAssertEqual(KokoroTTSService.prepForTTS(markdownAnswer),
                       SpeechTextNormalizer.normalize(markdownAnswer, for: .kokoro))
        XCTAssertEqual(KokoroTTSService.prepForTTS(markdownAnswer),
                       "Reign.\nHenry the Eighth ruled circa 1509 to 1547; see this.")
    }

    func testSupertonicEntryPointNormalizesMarkdownAndNumerals() {
        XCTAssertEqual(Supertonic3TTSService.spokenText(markdownAnswer),
                       "Reign.\nHenry the Eighth ruled circa 1509 to 1547; see this.")
        XCTAssertEqual(Supertonic3TTSService.spokenText("**"), "")
    }

    func testSystemEntryPointOnlyCleansMarkup() {
        XCTAssertEqual(SystemTTSService.spokenText(markdownAnswer),
                       "Reign.\nHenry VIII ruled c. 1509–1547; see this.")
    }

    func testRouteBugFixesReachTheKokoroPath() {
        XCTAssertEqual(KokoroTTSService.prepForTTS("the US Senate in the World War I-era"),
                       "the US Senate in the World War One era")
        XCTAssertEqual(KokoroTTSService.prepForTTS("[Kokoro](/kˈOkəɹO/) (test)"),
                       "[Kokoro](/kˈOkəɹO/), test")
    }
}

@MainActor
final class NarrationLanguageTests: XCTestCase {
    private final class MetadataReader: ZimReader, @unchecked Sendable {
        let metadata: ZimMetadata
        init(language: String) { metadata = ZimMetadata(name: "w", language: language) }
        var kind: ZimKind { .wikipedia }
        var hasFullTextIndex: Bool { false }
        var hasTitleIndex: Bool { false }
        var hasRoutingData: Bool { false }
        func read(path: String) throws -> ZimEntry? { nil }
        func readMainPage() throws -> ZimEntry? { nil }
    }

    func testNarratedArchiveLanguageComesFromZimMetadata() {
        let library = [
            ChatSession.LibraryEntry(url: URL(fileURLWithPath: "/z/wikipedia_fr_all_maxi.zim"),
                                     reader: MetadataReader(language: "fra")),
            ChatSession.LibraryEntry(url: URL(fileURLWithPath: "/z/wikipedia_en_all_maxi.zim"),
                                     reader: MetadataReader(language: "eng")),
        ]
        let fr = ChatSession.speechLanguage(forZim: "wikipedia_fr_all_maxi.zim", in: library)
        XCTAssertEqual(fr, "fr")
        XCTAssertEqual(SpeechLanguagePolicy.route(contentLanguage: fr), .system(languageCode: "fr"))
        let en = ChatSession.speechLanguage(forZim: "wikipedia_en_all_maxi.zim", in: library)
        XCTAssertEqual(SpeechLanguagePolicy.route(contentLanguage: en), .neural)
        XCTAssertNil(ChatSession.speechLanguage(forZim: "missing.zim", in: library))
        XCTAssertNil(ChatSession.speechLanguage(forZim: nil, in: library))
    }
}

final class AutomaticVoicePolicyTests: XCTestCase {
    func testKokoroRequiresInstalledAssetsAndMeasuredHeadroom() {
        XCTAssertTrue(TTSFactory.prefersKokoroAutomatically(assetsInstalled: true,
            availableMemoryMB: 3500, thermallyConstrained: false))
        for memory in [0.0, -1, 3499, Double.nan, Double.infinity] {
            XCTAssertFalse(TTSFactory.prefersKokoroAutomatically(assetsInstalled: true,
                availableMemoryMB: memory, thermallyConstrained: false))
        }
        XCTAssertFalse(TTSFactory.prefersKokoroAutomatically(assetsInstalled: false,
            availableMemoryMB: 8000, thermallyConstrained: false))
        XCTAssertFalse(TTSFactory.prefersKokoroAutomatically(assetsInstalled: true,
            availableMemoryMB: 8000, thermallyConstrained: true))
    }
}

final class SupertonicRuntimeTests: XCTestCase {
    func testRealRuntimeWarmupAndReuseWithoutPlayback() async throws {
        guard ProcessInfo.processInfo.environment["ZIMFO_TEST_SUPERTONIC_RUNTIME"] == "1" else {
            throw XCTSkip("Opt-in real Core ML model test")
        }
        guard Supertonic3Assets.readyForSilentWarmup else { throw XCTSkip("Cached models required") }
        let start = Date()
        try await Supertonic3TTSService.prewarmRuntime()
        let warmed = Date()
        let first = Supertonic3TTSService()
        let text = "Arnold Alois Schwarzenegger is an Austrian and American actor and former politician."
        let one = try await first.synthesizeWithoutPlayback(text)
        let second = Supertonic3TTSService()
        let beforeSecond = Date()
        try await second.prepareForConversation()
        let two = try await second.synthesizeWithoutPlayback(text)
        XCTAssertGreaterThan(one.sampleCount, 0)
        XCTAssertGreaterThan(two.sampleCount, 0)
        print("SUPERTONIC-REUSE warm=\(warmed.timeIntervalSince(start)) first=\(beforeSecond.timeIntervalSince(warmed)) second=\(Date().timeIntervalSince(beforeSecond))")
    }
}
