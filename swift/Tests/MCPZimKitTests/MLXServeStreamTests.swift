// SPDX-License-Identifier: MIT

import XCTest
@testable import MCPZimKit

final class MLXServeStreamTests: XCTestCase {
    /// A streamed /v1/completions reply in mlx-serve's shape: text chunks, a
    /// finish chunk carrying server timings, the include_usage chunk, [DONE].
    private let stream = [
        ": keepalive",
        #"data: {"id":"cmpl-1","object":"text_completion.chunk","choices":[{"index":0,"text":"Hel","logprobs":null,"finish_reason":null}]}"#,
        "",
        #"data: {"id":"cmpl-1","object":"text_completion.chunk","choices":[{"index":0,"text":"lo","logprobs":null,"finish_reason":null}]}"#,
        #"data: {"id":"cmpl-1","object":"text_completion.chunk","choices":[{"index":0,"text":"","logprobs":null,"finish_reason":"stop"}],"timings":{"prompt_n":900,"cached_n":850,"prompt_ms":120.5,"prompt_per_second":414.9,"predicted_n":2,"predicted_ms":40.0,"predicted_per_second":50.0,"tokenize_ms":0.000}}"#,
        #"data: {"id":"cmpl-1","object":"text_completion.chunk","choices":[],"usage":{"prompt_tokens":900,"completion_tokens":2,"total_tokens":902,"prompt_tokens_details":{"cached_tokens":850}}}"#,
        "data: [DONE]",
    ]

    func testTextIsYieldedAndServerCountsAndClocksLand() throws {
        var p = MLXServeSSEParser()
        var text = ""
        var done = false
        for line in stream {
            switch try p.feed(line: line) {
            case .text(let s): text += s
            case .done: done = true
            case nil: break
            }
        }
        XCTAssertEqual(text, "Hello")
        XCTAssertTrue(done)
        XCTAssertEqual(p.summary.promptTokens, 900)
        XCTAssertEqual(p.summary.cachedTokens, 850)
        XCTAssertEqual(p.summary.completionTokens, 2)
        XCTAssertEqual(p.summary.prefillMs, 120.5)
        XCTAssertEqual(p.summary.decodeTokensPerSecond, 50.0)
        XCTAssertEqual(p.summary.finishReason, "stop")
    }

    func testAServerWithoutTimingsLeavesTheClocksUnknown() throws {
        var p = MLXServeSSEParser()
        _ = try p.feed(line: #"data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":1}}"#)
        XCTAssertNil(p.summary.prefillMs)
        XCTAssertEqual(p.summary.promptTokens, 5)
    }

    func testAnErrorEventThrowsTheServersMessage() {
        var p = MLXServeSSEParser()
        XCTAssertThrowsError(try p.feed(line: #"data: {"error":{"message":"prompt too long","type":"invalid_request_error"}}"#)) {
            XCTAssertEqual($0 as? MLXServeSSEParser.ParseError, .server("prompt too long"))
        }
    }

    func testRequestBodyAsksForAStreamWithUsage() throws {
        let body = MLXServeRequest(
            model: "Qwen4-35B-A3B-4bit", prompt: "<|im_start|>user\nhi", maxTokens: 64,
            temperature: 0.7, topP: 0.95, topK: 20, stop: ["<|im_end|>"]).body()
        let obj = try XCTUnwrap(try JSONSerialization.jsonObject(with: body) as? [String: Any])
        XCTAssertEqual(obj["prompt"] as? String, "<|im_start|>user\nhi")
        XCTAssertEqual(obj["stream"] as? Bool, true)
        XCTAssertEqual((obj["stream_options"] as? [String: Any])?["include_usage"] as? Bool, true)
        XCTAssertEqual(obj["top_k"] as? Int, 20)
        XCTAssertEqual(obj["stop"] as? [String], ["<|im_end|>"])
        XCTAssertNil(obj["presence_penalty"])
    }
}
