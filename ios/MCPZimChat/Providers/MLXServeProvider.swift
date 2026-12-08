// SPDX-License-Identifier: MIT
//
// mlx-serve as a chat engine. The host renders the prompt with this
// provider's `template` exactly as it does for the in-process engines, and
// the provider posts it to mlx-serve's raw `/v1/completions`, so switching
// engines changes the engine and nothing else. The server reports its own
// prefill/decode clocks and KV reuse, which land in `GenerationStats` with
// runtime "mlxserve" beside the llama.cpp and MLX rows.
//
// The server is either a Mac/LAN instance (`baseURL`) or, in a build that
// links `libmlxserve.a` with `MCPZIM_MLXSERVE`, the same engine in-process
// on 127.0.0.1 (`mlxserve_start`, from mlx-serve's `zig build ios-lib`).

import Foundation
import MCPZimKit

#if MCPZIM_MLXSERVE
@_silgen_name("mlxserve_start")
private func mlxserve_start(
    _ modelsDir: UnsafePointer<CChar>, _ host: UnsafePointer<CChar>,
    _ port: UInt16, _ ctxSize: UInt32, _ maxResident: UInt32) -> Int32
#endif

public final class MLXServeProvider: ModelProvider, @unchecked Sendable {
    public let id: String
    public let displayName: String
    public let approximateMemoryMB: Int
    public let supportsToolCalls = true
    public let template: any ModelTemplate
    /// The id or absolute path the server loads (`/v1/load-model`).
    public let serverModel: String
    public let samplingProfile: GenerationSamplingProfile?

    public static let baseURLKey = "mlxServeBaseURL"
    /// Read per request so a Settings change applies without reloading.
    public var baseURL: URL {
        let raw = UserDefaults.standard.string(forKey: Self.baseURLKey) ?? ""
        return URL(string: raw.isEmpty ? "http://127.0.0.1:8080" : raw)!
    }

    private let lock = NSLock()
    private var state: ModelLoadState = .notLoaded
    private var stateContinuations: [UUID: AsyncStream<ModelLoadState>.Continuation] = [:]
    private var storedStats: GenerationStats?
    private var activeTask: Task<Void, Never>?

    public init(
        id: String, displayName: String, serverModel: String,
        approximateMemoryMB: Int, template: any ModelTemplate,
        samplingProfile: GenerationSamplingProfile? = nil
    ) {
        self.id = id
        self.displayName = displayName
        self.serverModel = serverModel
        self.approximateMemoryMB = approximateMemoryMB
        self.template = template
        self.samplingProfile = samplingProfile
    }

    public var lastGenerationStats: GenerationStats? { lock.withLock { storedStats } }

    public func stateStream() -> AsyncStream<ModelLoadState> {
        AsyncStream { cont in
            let key = UUID()
            let current = lock.withLock { () -> ModelLoadState in
                stateContinuations[key] = cont
                return state
            }
            cont.yield(current)
            cont.onTermination = { [weak self] _ in
                self?.lock.withLock { self?.stateContinuations[key] = nil }
            }
        }
    }

    private func set(_ new: ModelLoadState) {
        let conts = lock.withLock { () -> [AsyncStream<ModelLoadState>.Continuation] in
            state = new
            return Array(stateContinuations.values)
        }
        conts.forEach { $0.yield(new) }
    }

    public func load() async throws {
        set(.loading)
        do {
            #if MCPZIM_MLXSERVE
            Self.startInProcessServerOnce()
            #endif
            try await waitForHealth()
            try await post("/v1/load-model", ["model": serverModel, "default": true])
            set(.ready)
        } catch {
            set(.failed(error.localizedDescription))
            throw error
        }
    }

    public func unload() async {
        try? await post("/v1/unload-model", ["model": serverModel])
        set(.notLoaded)
    }

    public func cancelGeneration() {
        lock.withLock { activeTask }?.cancel()
    }

    public func formatTranscript(systemPreamble: String, turns: [ChatTurn]) -> String {
        template.renderTranscript(systemPreamble: systemPreamble, tools: [], turns: turns)
    }

    public func generate(
        prompt: String, parameters: GenerationParameters
    ) -> AsyncThrowingStream<String, Error> {
        let profile = parameters.useModelSamplingProfile ? samplingProfile : nil
        let request = MLXServeRequest(
            model: serverModel, prompt: prompt, maxTokens: parameters.maxTokens,
            temperature: profile?.temperature ?? parameters.temperature,
            topP: profile?.topP ?? parameters.topP,
            topK: profile?.topK ?? parameters.topK,
            presencePenalty: profile?.presencePenalty ?? 0,
            stop: Array(Set(parameters.stopSequences + template.stopMarkers)).sorted())
        var urlRequest = URLRequest(url: baseURL.appendingPathComponent("v1/completions"))
        urlRequest.httpMethod = "POST"
        urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        urlRequest.httpBody = request.body()
        urlRequest.timeoutInterval = 600
        let req = urlRequest

        return AsyncThrowingStream { continuation in
            let task = Task { [weak self] in
                guard let self else { return }
                let started = Date()
                var firstToken: Date?
                var parser = MLXServeSSEParser()
                do {
                    let (bytes, response) = try await URLSession.shared.bytes(for: req)
                    if let http = response as? HTTPURLResponse, http.statusCode != 200 {
                        var body = ""
                        for try await line in bytes.lines { body += line }
                        throw MLXServeError.http(http.statusCode, body)
                    }
                    for try await line in bytes.lines {
                        try Task.checkCancellation()
                        switch try parser.feed(line: line) {
                        case .text(let s):
                            if firstToken == nil { firstToken = Date() }
                            continuation.yield(s)
                        case .done, nil:
                            break
                        }
                    }
                    self.record(parser.summary, started: started, firstToken: firstToken)
                    continuation.finish()
                } catch {
                    if Task.isCancelled {
                        var s = parser.summary
                        s.finishReason = "cancelled"
                        self.record(s, started: started, firstToken: firstToken)
                        continuation.finish()
                    } else {
                        continuation.finish(throwing: error)
                    }
                }
            }
            lock.withLock { activeTask = task }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Prefer the server's clocks; the client stopwatch only fills what it did not send.
    private func record(_ s: MLXServeSummary, started: Date, firstToken: Date?) {
        let total = Date().timeIntervalSince(started)
        let ttft = firstToken.map { $0.timeIntervalSince(started) } ?? total
        let stats = GenerationStats(
            runtime: "mlxserve", modelID: id,
            promptTokens: s.promptTokens, reusedTokens: s.cachedTokens,
            prefillSeconds: s.prefillMs.map { $0 / 1000 } ?? ttft,
            ttftSeconds: ttft,
            outputTokens: s.completionTokens,
            decodeTokensPerSecond: s.decodeTokensPerSecond ?? 0,
            totalSeconds: total,
            // Remote: the client's footprint, not the engine's. In-process: both.
            peakFootprintMB: MemoryStats.physFootprintMB(),
            stopReason: s.finishReason)
        lock.withLock { storedStats = stats }
    }

    private func waitForHealth() async throws {
        let url = baseURL.appendingPathComponent("health")
        for _ in 0..<120 {
            if let (_, r) = try? await URLSession.shared.data(from: url),
               (r as? HTTPURLResponse)?.statusCode == 200 { return }
            try await Task.sleep(nanoseconds: 500_000_000)
        }
        throw MLXServeError.unreachable(baseURL.absoluteString)
    }

    private func post(_ path: String, _ body: [String: Any]) async throws {
        var r = URLRequest(url: baseURL.appendingPathComponent(String(path.dropFirst())))
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try JSONSerialization.data(withJSONObject: body)
        r.timeoutInterval = 900  // a cold load of a large pack
        let (data, resp) = try await URLSession.shared.data(for: r)
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard code == 200 else {
            throw MLXServeError.http(code, String(decoding: data, as: UTF8.self))
        }
    }

    #if MCPZIM_MLXSERVE
    private static let startOnce: Void = {
        let models = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("mlx-serve/models").path
        try? FileManager.default.createDirectory(atPath: models, withIntermediateDirectories: true)
        // ctx 0 = mlx-serve's auto context: our tools prompt alone is ~6k tokens, past a fixed 4096.
        Thread.detachNewThread {
            _ = mlxserve_start(models, "127.0.0.1", 8080, 0, 1)
        }
    }()
    private static func startInProcessServerOnce() { _ = startOnce }
    #endif
}

public enum MLXServeError: LocalizedError {
    case http(Int, String)
    case unreachable(String)

    public var errorDescription: String? {
        switch self {
        case .http(let code, let body): return "mlx-serve HTTP \(code): \(body.prefix(300))"
        case .unreachable(let url): return "mlx-serve is not answering at \(url)"
        }
    }
}
