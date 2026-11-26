// MCPZim patch test (see MCPZIM_PATCHES.md): NaiveStreamingDetokenizer must
// keep its per-`next()` decode window bounded on a long newline-free stream
// while still emitting exactly the full decoded text.

import Foundation
import XCTest

@testable import MLXLMCommon

private final class CountingTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
    private(set) var largestDecode = 0

    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        largestDecode = max(largestDecode, tokenIds.count)
        return tokenIds.map { $0 == 2 ? " b" : "a" }.joined()
    }

    func convertTokenToId(_ token: String) -> Int? { 1 }
    func convertIdToToken(_ id: Int) -> String? { "a" }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

final class MCPZimBoundedDetokenizerTests: XCTestCase {
    func testLongStreamRetainsOutputWhileBoundingDecodeHistory() {
        let tokenizer = CountingTokenizer()
        var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
        var output = ""
        var expected = ""
        for i in 0 ..< 200 {
            let token = i % 3 == 0 ? 2 : 1
            expected += token == 2 ? " b" : "a"
            detokenizer.append(token: token)
            output += detokenizer.next() ?? ""
        }
        output += detokenizer.finish() ?? ""

        XCTAssertEqual(output, expected)
        XCTAssertLessThanOrEqual(
            tokenizer.largestDecode, NaiveStreamingDetokenizer.maxSegmentTokens + 1)
    }
}
