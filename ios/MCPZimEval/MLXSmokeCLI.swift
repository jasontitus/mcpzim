// SPDX-License-Identifier: MIT
//
// `MCPZimEvalCLI --mlx-smoke` — deterministic regression smoke for the MLX
// LLM stack (mlx-swift / mlx-swift-lm / swift-transformers). Added for the
// 2026-11 MLX upgrade so a before/after run of the SAME binary path the app
// uses (`Gemma4Provider.generate`, `NaiveStreamingDetokenizer`, the prompt
// cache LCP reuse) can be diffed byte-for-byte.
//
// Every generation is greedy (temperature 0) and the prompts are fixed, so
// two runs on the same stack produce identical text; a stack change shows up
// as a text diff plus tok/s deltas.
//
//   MCPZimEvalCLI --mlx-smoke [--variant gemma4-e2b-it-4bit] [--quant-kv]
//                 [--json out.json] [--cache-limit-mb N]
//
// `--quant-kv` installs the `.balanced` iPhone DeviceProfile override so the
// provider passes `kvBits: 4` and the phone-only `QuantizedKVCache` path
// (Gemma 4 donor/KV-shared layers in particular) runs on the Mac.

import Foundation
import MCPZimKit
import MLX
import Tokenizers

enum MLXSmokeCLI {
    struct Variant {
        let id: String
        let repo: String
        let template: any ModelTemplate
    }

    static let variants: [Variant] = [
        .init(id: "gemma4-e2b-it-4bit", repo: "mlx-community/gemma-4-e2b-it-4bit",
              template: Gemma4Template()),
        .init(id: "qwen35-4b-4bit", repo: "mlx-community/Qwen3.5-4B-MLX-4bit",
              template: QwenChatMLTemplate()),
    ]

    nonisolated(unsafe) static var cacheLimitOverrideMB: Int?

    static let systemPreamble = "You are a concise, factual assistant. Answer in two or three sentences."

    static let prompts: [(name: String, text: String)] = [
        ("capital", "What is the capital of Lithuania, and on what river does it sit?"),
        ("photosynthesis", "Explain photosynthesis to a ten-year-old."),
        ("punctuation", "Write one sentence that uses a comma, a question mark, an apostrophe, and the word don't."),
        ("long_list", "List the first twelve chemical elements by atomic number, one per line, with their symbols."),
    ]

    /// Strings whose exact decode matters: spaces before punctuation are
    /// what swift-transformers 1.4.0's `clean_up_tokenization_spaces`
    /// default flip changes. A round-trip must be lossless.
    static let roundTripStrings = [
        "Hello , world . Is it ? Yes ! I 'm sure they 're right , it 's fine .",
        "{\"name\": \"search\", \"arguments\": {\"query\": \"Vilnius , Lithuania\"}}",
        "Don't stop — it's 5 p.m. in São Paulo; naïve café résumé 東京 🚀.",
    ]

    struct CaseResult: Encodable {
        let name: String
        /// Exact rendered prompt (lets an external reference, e.g. Python
        /// mlx-lm, replay the identical input).
        let prompt: String
        let output: String
        let promptTokens: Int
        let reusedTokens: Int
        let outputTokens: Int
        let prefillSeconds: Double
        let ttftSeconds: Double
        let decodeTokensPerSecond: Double
        let stopReason: String
    }

    struct RoundTrip: Encodable {
        let input: String
        let tokenCount: Int
        let decoded: String
        let lossless: Bool
    }

    struct VariantReport: Encodable {
        let variant: String
        let quantizedKV: Bool
        let cases: [CaseResult]
        let roundTrips: [RoundTrip]
    }

    static func run(args inputArgs: [String]) async {
        var filters: [String] = []
        var quantKV = false
        var jsonPath: String?
        var cacheLimitMB: Int?
        var args = inputArgs[...]
        while let a = args.first {
            args = args.dropFirst()
            switch a {
            case "--variant":
                guard let v = args.first else { exit(2) }
                filters.append(v); args = args.dropFirst()
            case "--quant-kv":
                quantKV = true
            case "--json":
                guard let v = args.first else { exit(2) }
                jsonPath = v; args = args.dropFirst()
            case "--cache-limit-mb":
                // Overrides the DeviceProfile MLX buffer-cache cap the
                // provider installs at init (A/B the cap independently of
                // the KV mode).
                guard let v = args.first.flatMap({ Int($0) }) else { exit(2) }
                cacheLimitMB = v; args = args.dropFirst()
            default:
                FileHandle.standardError.write(Data("[smoke] unknown argument: \(a)\n".utf8))
                exit(2)
            }
        }
        if quantKV { DeviceProfile.override = .balanced }
        cacheLimitOverrideMB = cacheLimitMB
        print("[smoke] device profile: \(DeviceProfile.current.label) · quantizedKV=\(DeviceProfile.current.useQuantizedKVCache)")

        var reports: [VariantReport] = []
        var failed = false
        for v in variants where filters.isEmpty || filters.contains(where: { v.id.contains($0) }) {
            do {
                reports.append(try await runVariant(v, quantKV: quantKV))
            } catch {
                print("[smoke] \(v.id) FAILED: \(error)")
                failed = true
            }
        }
        if let jsonPath {
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys]
            do {
                try enc.encode(reports).write(to: URL(fileURLWithPath: jsonPath))
                print("[smoke] wrote \(jsonPath)")
            } catch {
                print("[smoke] could not write \(jsonPath): \(error)")
                failed = true
            }
        }
        exit(failed || reports.isEmpty ? 1 : 0)
    }

    private static func runVariant(_ v: Variant, quantKV: Bool) async throws -> VariantReport {
        let provider = Gemma4Provider(
            id: v.id, displayName: v.id, huggingFaceRepo: v.repo, template: v.template)
        provider.debugSink = { line in
            if line.hasPrefix("cache HIT") || line.hasPrefix("cache MISS")
                || line.hasPrefix("generateTokens") || line.contains("threw")
            {
                print("  [provider] \(line)")
            }
        }
        if let mb = Self.cacheLimitOverrideMB {
            Memory.cacheLimit = mb * 1024 * 1024
        }
        print("[smoke] MLX cache limit: \(Memory.cacheLimit / 1_048_576) MB")
        try await provider.load()
        var cases: [CaseResult] = []

        func generate(_ name: String, _ prompt: String, maxTokens: Int) async throws -> String {
            let params = GenerationParameters(
                maxTokens: maxTokens, temperature: 0, topP: 1, topK: 0,
                useModelSamplingProfile: false)
            var out = ""
            for try await chunk in provider.generate(prompt: prompt, parameters: params) {
                out += chunk
            }
            let s = provider.lastGenerationStats
            let result = CaseResult(
                name: name, prompt: prompt, output: out,
                promptTokens: s?.promptTokens ?? -1, reusedTokens: s?.reusedTokens ?? -1,
                outputTokens: s?.outputTokens ?? -1, prefillSeconds: s?.prefillSeconds ?? -1,
                ttftSeconds: s?.ttftSeconds ?? -1,
                decodeTokensPerSecond: s?.decodeTokensPerSecond ?? -1,
                stopReason: s?.stopReason ?? "?")
            cases.append(result)
            print(String(format: "[smoke] %@ · %@ · prompt=%d reused=%d out=%d · prefill=%.3fs ttft=%.3fs decode=%.2f tok/s · stop=%@",
                         v.id, name, result.promptTokens, result.reusedTokens, result.outputTokens,
                         result.prefillSeconds, result.ttftSeconds, result.decodeTokensPerSecond,
                         result.stopReason))
            print("  >>> " + out.replacingOccurrences(of: "\n", with: "\n  >>> "))
            return out
        }

        // Single-turn fixed prompts (each a cache MISS: the prompts diverge).
        for p in prompts {
            let prompt = v.template.renderTranscript(
                systemPreamble: systemPreamble, tools: [],
                turns: [ChatTurn(role: .user, text: p.text)])
            _ = try await generate(p.name, prompt, maxTokens: 96)
        }

        // Multi-turn: turn 2 extends turn 1's transcript, so the provider
        // must report an LCP cache HIT and decode against the reused cache
        // (with --quant-kv this is the QuantizedKVCache-reuse path).
        let t1User = "Tell me briefly about the history of Vilnius."
        let t1Prompt = v.template.renderTranscript(
            systemPreamble: systemPreamble, tools: [],
            turns: [ChatTurn(role: .user, text: t1User)])
        let t1 = try await generate("multiturn_1", t1Prompt, maxTokens: 160)
        let cleaned = v.template.stripReasoning(t1)
        let t2Prompt = v.template.renderTranscript(
            systemPreamble: systemPreamble, tools: [],
            turns: [ChatTurn(role: .user, text: t1User),
                    ChatTurn(role: .assistant, text: cleaned),
                    ChatTurn(role: .user, text: "When did it become the capital?")])
        _ = try await generate("multiturn_2", t2Prompt, maxTokens: 96)

        // Abandoned stream, as ChatSession does when it sees a tool call: stop
        // reading after a few chunks and IMMEDIATELY start the next turn. The
        // abandoned turn's tail (token commit, producer drain, post-turn
        // quantization) must finish before the next turn touches the cache;
        // with --quant-kv a race here broke the cache (offset assertion).
        let a1User = "List three facts about the Grand Duchy of Lithuania."
        let a1Prompt = v.template.renderTranscript(
            systemPreamble: systemPreamble, tools: [],
            turns: [ChatTurn(role: .user, text: a1User)])
        var partial = ""
        var chunks = 0
        let abandonParams = GenerationParameters(
            maxTokens: 160, temperature: 0, topP: 1, topK: 0, useModelSamplingProfile: false)
        for try await chunk in provider.generate(prompt: a1Prompt, parameters: abandonParams) {
            partial += chunk
            chunks += 1
            if chunks >= 8 { break }
        }
        print("[smoke] \(v.id) · abandoned_1 · read \(chunks) chunks then left the stream")
        let a2Prompt = v.template.renderTranscript(
            systemPreamble: systemPreamble, tools: [],
            turns: [ChatTurn(role: .user, text: a1User),
                    ChatTurn(role: .assistant, text: v.template.stripReasoning(partial)),
                    ChatTurn(role: .user, text: "Continue, briefly.")])
        let a2 = try await generate("abandoned_2", a2Prompt, maxTokens: 64)
        let a3Prompt = v.template.renderTranscript(
            systemPreamble: systemPreamble, tools: [],
            turns: [ChatTurn(role: .user, text: a1User),
                    ChatTurn(role: .assistant, text: v.template.stripReasoning(partial)),
                    ChatTurn(role: .user, text: "Continue, briefly."),
                    ChatTurn(role: .assistant, text: v.template.stripReasoning(a2)),
                    ChatTurn(role: .user, text: "And its capital?")])
        _ = try await generate("abandoned_3", a3Prompt, maxTokens: 48)

        // Raw-token reasoning check (Qwen only): drop the empty
        // `<think></think>` block the template injects so the model opens its
        // own reasoning span. The provider streams raw tokens, so `<think>`
        // text must still arrive in the stream (mlx-swift-lm 3.33's
        // `.reasoning` split only applies to its `Generation` stream API).
        if v.template is QwenChatMLTemplate {
            var raw = v.template.renderTranscript(
                systemPreamble: systemPreamble, tools: [],
                turns: [ChatTurn(role: .user, text: "Is 91 prime?")])
            if raw.hasSuffix("<think>\n\n</think>\n\n") {
                raw = String(raw.dropLast("<think>\n\n</think>\n\n".count))
            }
            let thinking = try await generate("raw_thinking", raw, maxTokens: 64)
            print("[smoke] raw_thinking contains </think> or reasoning text: \(thinking.contains("</think>") || !thinking.isEmpty)")
            print("[smoke] raw_thinking stripReasoning → \(v.template.stripReasoning(thinking).count) chars")
        }

        let roundTrips = try await tokenizerRoundTrips(repo: v.repo)
        for r in roundTrips {
            print("[smoke] round-trip \(r.lossless ? "OK  " : "DIFF") \(r.tokenCount) tok · \(r.decoded)")
        }
        await provider.unload()
        return VariantReport(variant: v.id, quantizedKV: quantKV, cases: cases, roundTrips: roundTrips)
    }

    /// Encode→decode through swift-transformers directly (the same
    /// `PreTrainedTokenizer` MLXHuggingFace wraps for the app).
    private static func tokenizerRoundTrips(repo: String) async throws -> [RoundTrip] {
        let root = ProcessInfo.processInfo.environment["MCPZIM_HF_CACHE"]
            ?? "\(NSHomeDirectory())/.cache/huggingface/hub"
        let snapshots = URL(fileURLWithPath: root)
            .appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--"))
            .appendingPathComponent("snapshots")
        guard let snap = try FileManager.default.contentsOfDirectory(atPath: snapshots.path).sorted().first
        else { return [] }
        let tokenizer = try await AutoTokenizer.from(modelFolder: snapshots.appendingPathComponent(snap))
        return roundTripStrings.map { s in
            let ids = tokenizer.encode(text: s, addSpecialTokens: false)
            let decoded = tokenizer.decode(tokens: ids, skipSpecialTokens: false)
            return RoundTrip(input: s, tokenCount: ids.count, decoded: decoded, lossless: decoded == s)
        }
    }
}
