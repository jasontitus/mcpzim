import Foundation
import XCTest
@testable import TensorFoldProvider

final class TensorFoldProviderTests: XCTestCase {
    var dir: URL!

    override func setUp() {
        dir = FileManager.default.temporaryDirectory.appendingPathComponent("tf-\(UUID().uuidString)")
        try! FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try! Data(#"{"model_type":"qwen4_moe"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        UserDefaults.standard.set(dir.path, forKey: TensorFoldProvider.modelDirKey)
    }

    override func tearDown() {
        UserDefaults.standard.removeObject(forKey: TensorFoldProvider.modelDirKey)
        try? FileManager.default.removeItem(at: dir)
    }

    func collect(_ p: TensorFoldProvider, _ params: GenerationParameters, onFirst: (() -> Void)? = nil) async throws -> String {
        var out = ""
        for try await piece in p.generate(prompt: "<|im_start|>user\nhi<|im_end|>\n", parameters: params) {
            if out.isEmpty { onFirst?() }
            out += piece
        }
        return out
    }

    func testExpertCacheLeavesEngineStateAndAppHeadroom() {
        // 16K context: (16384 - 4096) x 22,400 B = 262 MB of state; 5000 - 2900 - 262 - 700 = 1138 -> 1088.
        XCTAssertEqual(TensorFoldProvider.expertCacheMB(requested: 1536, availableMB: 5000, context: 16384), 1088)
        XCTAssertEqual(TensorFoldProvider.expertCacheMB(requested: 1536, availableMB: 9000, context: 4096), 1536)
        XCTAssertEqual(TensorFoldProvider.expertCacheMB(requested: 1536, availableMB: 3000, context: 16384), 128)
        XCTAssertEqual(TensorFoldProvider.expertCacheMB(requested: 1536, availableMB: nil, context: 16384), 1536)
    }

    func testFindsOnlyQwen4Configs() {
        XCTAssertTrue(TensorFoldProvider.isQwen4Config(Data(#"{"model_type":"qwen4_moe"}"#.utf8)))
        XCTAssertFalse(TensorFoldProvider.isQwen4Config(Data(#"{"model_type":"qwen3_5_moe"}"#.utf8)))
        XCTAssertFalse(TensorFoldProvider.isQwen4Config(Data("not json".utf8)))
    }

    func testStreamsTheReplyAndRecordsEngineStats() async throws {
        let p = TensorFoldProvider()
        try await p.load()
        let text = try await collect(p, GenerationParameters(maxTokens: 64))
        XCTAssertEqual(text, "Hello world <tool_call><function=search></tool_call> tail")
        let s = try XCTUnwrap(p.lastGenerationStats)
        XCTAssertEqual(s.runtime, "tensorfold")
        XCTAssertEqual(s.outputTokens, 6)
        XCTAssertEqual(s.stopReason, "eos")
        XCTAssertEqual(s.reusedTokens, 0)
        XCTAssertEqual(s.prefillSeconds, 0.25)
        // The second turn reuses the stream: the prompt counts what was kept.
        _ = try await collect(p, GenerationParameters(maxTokens: 64))
        let s2 = try XCTUnwrap(p.lastGenerationStats)
        XCTAssertEqual(s2.reusedTokens, 40)
        XCTAssertEqual(s2.promptTokens, 40 + "<|im_start|>user\nhi<|im_end|>\n".utf8.count)
        await p.unload()
    }

    func testStopSequenceEndsTheTurnAfterItsPiece() async throws {
        let p = TensorFoldProvider()
        try await p.load()
        let text = try await collect(p, GenerationParameters(maxTokens: 64, stopSequences: ["</tool_call>"]))
        XCTAssertEqual(text, "Hello world <tool_call><function=search></tool_call>")
        XCTAssertEqual(p.lastGenerationStats?.stopReason, "stop_sequence")
        XCTAssertEqual(p.lastGenerationStats?.outputTokens, 5)
    }

    func testMaxTokens() async throws {
        let p = TensorFoldProvider()
        try await p.load()
        let text = try await collect(p, GenerationParameters(maxTokens: 2))
        XCTAssertEqual(text, "Hello world")
        XCTAssertEqual(p.lastGenerationStats?.stopReason, "max_tokens")
    }

    func testCancelStopsAtTheNextPiece() async throws {
        let p = TensorFoldProvider()
        try await p.load()
        let text = try await collect(p, GenerationParameters(maxTokens: 64), onFirst: { p.cancelGeneration() })
        XCTAssertTrue(text.hasPrefix("Hello"))
        XCTAssertLessThan(text.count, "Hello world <tool_call><function=search></tool_call> tail".count)
        XCTAssertEqual(p.lastGenerationStats?.stopReason, "cancelled")
    }

    func testContextFullIsANamedError() async throws {
        let p = TensorFoldProvider()
        try await p.load()
        do {
            _ = try await collect(p, GenerationParameters(maxTokens: 999))
            XCTFail("expected ContextFull")
        } catch {
            XCTAssertEqual(error.localizedDescription, "The conversation no longer fits TensorFold's context: start a new chat.")
        }
        XCTAssertEqual(p.lastGenerationStats?.stopReason, "error:ContextFull")
    }

    func testGenerateBeforeLoadFails() async throws {
        let p = TensorFoldProvider()
        do {
            _ = try await collect(p, GenerationParameters())
            XCTFail("expected notLoaded")
        } catch let e as TensorFoldError {
            guard case .notLoaded = e else { return XCTFail("\(e)") }
        }
    }

    func testMissingModelFolderFailsTheLoad() async throws {
        UserDefaults.standard.set(dir.appendingPathComponent("nope").path, forKey: TensorFoldProvider.modelDirKey)
        let p = TensorFoldProvider()
        do {
            try await p.load()
            XCTFail("expected noModel")
        } catch let e as TensorFoldError {
            guard case .noModel = e else { return XCTFail("\(e)") }
        }
    }
}
