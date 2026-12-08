// SPDX-License-Identifier: MIT

import XCTest
@testable import MCPZimKit

final class Qwen4TemplateTests: XCTestCase {
    private let t = Qwen4Template()
    private let near = ModelToolDeclaration(
        name: "near", description: "Find places",
        parameters: [.init(name: "place", type: .string, description: "Where", required: true)])

    /// Bytes from the pack's chat_template.jinja with enable_thinking=false.
    func testToolRoundTripMatchesTheCheckpointTemplateByteForByte() {
        let prompt = t.renderTranscript(
            systemPreamble: "You are Zimfo.", tools: [near],
            turns: [
                ChatTurn(role: .user, text: "Bars near X"),
                ChatTurn(role: .assistant, text: t.formatToolCall(name: "near", arguments: ["place": "X"])),
                ChatTurn(role: .tool, text: t.formatToolResponse(name: "near", payload: ["n": 2])),
            ])
        let expected =
            "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\n"
            + "You may call one or more functions to assist with the user query.\n\n"
            + "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
            + #"{"type": "function", "function": {"name": "near", "description": "Find places", "parameters": {"type": "object", "properties": {"place": {"type": "string", "description": "Where"}}, "required": ["place"]}}}"#
            + "\n</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            + "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>system\nYou are Zimfo.<|im_end|>\n"
            + "<|im_start|>user\nBars near X<|im_end|>\n"
            + "<|im_start|>assistant\n<think></think><tool_call>\n<function=near>\n<parameter=place>\nX\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            + "<|im_start|>tool\n{\"n\": 2}\n<|im_end|>\n"
            + "<|im_start|>assistant\n<think></think>"
        XCTAssertEqual(prompt, expected)
    }

    func testNoToolsNoPreambleIsTheEffortTurnAlone() {
        XCTAssertEqual(
            t.renderTranscript(systemPreamble: "", tools: [], turns: [ChatTurn(role: .user, text: "hi")]),
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                + "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>")
    }

    /// The next turn's prompt extends the previous prompt + its answer, so a KV prefix is reused.
    func testTranscriptIsAppendOnlyAcrossTurns() {
        let first = t.renderTranscript(systemPreamble: "S", tools: [near], turns: [ChatTurn(role: .user, text: "q1")])
        let second = t.renderTranscript(
            systemPreamble: "S", tools: [near],
            turns: [
                ChatTurn(role: .user, text: "q1"),
                ChatTurn(role: .assistant, text: "a1"),
                ChatTurn(role: .user, text: "q2"),
            ])
        XCTAssertTrue(second.hasPrefix(first + "a1<|im_end|>\n"))
    }

    func testParsesAnXmlCallWithTypedValues() throws {
        let out = "Let me look.<tool_call>\n<function=near>\n<parameter=place>\nNorth Beach\n</parameter>\n"
            + "<parameter=limit>\n5\n</parameter>\n<parameter=kinds>\n[\"bar\", \"cafe\"]\n</parameter>\n"
            + "</function>\n</tool_call>"
        let m = try XCTUnwrap(t.firstToolCall(in: out))
        XCTAssertEqual(m.name, "near")
        XCTAssertEqual(m.arguments["place"] as? String, "North Beach")
        XCTAssertEqual(m.arguments["limit"] as? Int, 5)
        XCTAssertEqual(m.arguments["kinds"] as? [String], ["bar", "cafe"])
        XCTAssertEqual(String(out[m.range]).hasPrefix("<tool_call>"), true)
        XCTAssertTrue(out[m.range].hasSuffix("</tool_call>"))
    }

    func testFormatToolCallRoundTrips() throws {
        let args: [String: Any] = ["place": "SF", "radius_km": 1.5, "open": true, "kinds": ["bar"]]
        let m = try XCTUnwrap(t.firstToolCall(in: t.formatToolCall(name: "near", arguments: args)))
        XCTAssertEqual(m.name, "near")
        XCTAssertEqual(m.arguments["place"] as? String, "SF")
        XCTAssertEqual(m.arguments["radius_km"] as? Double, 1.5)
        XCTAssertEqual(m.arguments["open"] as? Bool, true)
        XCTAssertEqual(m.arguments["kinds"] as? [String], ["bar"])
    }

    func testAValueMaySpellTheCloseTag() throws {
        let out = "<tool_call>\n<function=note>\n<parameter=text>\nuse </parameter> here\n</parameter>\n</function>\n</tool_call>"
        let m = try XCTUnwrap(t.firstToolCall(in: out))
        XCTAssertEqual(m.arguments["text"] as? String, "use </parameter> here")
    }

    func testAStreamStillWritingTheCallDoesNotFire() {
        XCTAssertNil(t.firstToolCall(in: "<tool_call>\n<function=near>\n<parameter=place>\nNor"))
    }

    func testAClippedCallIsRecoveredAfterTheStream() throws {
        let out = "<tool_call>\n<function=near>\n<parameter=place>\nNorth Beach\n</parameter>\n</function>\n</tool"
        XCTAssertNil(t.firstToolCall(in: out))
        let m = try XCTUnwrap(t.firstToolCallAfterClip(in: out))
        XCTAssertEqual(m.arguments["place"] as? String, "North Beach")
        XCTAssertEqual(m.range.upperBound, out.endIndex, "the partial closer stays in the replayed call")
    }

    func testJsonCallsInQwen3StyleAreNotMistakenForQwen4Calls() {
        XCTAssertNil(t.firstToolCall(in: "<tool_call>\n{\"name\":\"near\",\"arguments\":{}}\n</tool_call>"))
    }

    func testStripReasoningDropsAThoughtTheModelWroteAnyway() {
        XCTAssertEqual(t.stripReasoning("scratch</think>The answer."), "The answer.")
    }

    func testStringsEscapeLikePythonJsonWithoutAsciiEscaping() {
        XCTAssertEqual(Qwen4Template.json(["k": "a\"b\nc é"]), #"{"k": "a\"b\nc é"}"#)
    }
}
