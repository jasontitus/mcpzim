import XCTest

/// llama.cpp state files are not a stable interchange format, so the app's
/// saved prompt-state key carries the Prism runtime tag. It went stale for
/// two runtime bumps (b9591 → b12220 → b12232) because nothing checked it;
/// this keeps the key and the vendored framework pin in lockstep.
final class LlamaRuntimePinTests: XCTestCase {
    private func repoFile(_ relative: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()  // MCPZimKitTests
            .deletingLastPathComponent()  // Tests
            .deletingLastPathComponent()  // swift
            .deletingLastPathComponent()  // repo root
        return try String(contentsOf: root.appendingPathComponent(relative), encoding: .utf8)
    }

    private func prismTags(in text: String) -> Set<String> {
        let regex = try! NSRegularExpression(pattern: "prism-b[0-9]+(?:-[0-9a-f]{7})?")
        let range = NSRange(text.startIndex..., in: text)
        return Set(regex.matches(in: text, range: range).compactMap {
            Range($0.range, in: text).map { String(text[$0]) }
        })
    }

    func testPromptStateCacheKeyMatchesPinnedPrismRuntime() throws {
        let manifest = try repoFile("ios/LocalPackages/llama.cpp-swift/Package.swift")
        let pinned = prismTags(in: manifest)
        XCTAssertEqual(pinned.count, 1, "Package.swift should name exactly one Prism tag: \(pinned)")
        let session = try repoFile("ios/MCPZimChat/Chat/ChatSession.swift")
        guard let keyLine = session.split(separator: "\n")
            .first(where: { $0.contains("mcpzim-llama-prefix-sequence-state") }) else {
            return XCTFail("prompt-state cache key not found in ChatSession.swift")
        }
        XCTAssertEqual(prismTags(in: String(keyLine)), pinned,
                       "Bump the prompt-state cache tag when the Prism runtime changes")
    }
}
