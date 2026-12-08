// SPDX-License-Identifier: MIT
//
// TensorFold's Qwen4 engine in-process: `libtfqwen4.a`, built from a
// TensorFold checkout and staged by ios/scripts/stage-tensorfold.sh, which
// also defines MCPZIM_TENSORFOLD for iPhone device builds. The host renders
// the prompt with `Qwen4Template` exactly as it does for mlx-serve, and
// `tf_qwen4_complete` prefills only what extends the last turn, so `[Perf]`
// rows compare the two engines on the same bytes (runtime "tensorfold").
//
// The model is TensorFold's pack (RadixArk/Qwen4-35B-A3B-NVFP4), a folder
// copied into the app's Documents. Routed experts stream from flash through
// a bounded cache; dense weights stay resident at 8 bits.

#if MCPZIM_TENSORFOLD
#if canImport(Darwin)
import Darwin
#endif
import Foundation
import MCPZimKit

public final class TensorFoldProvider: ModelProvider, @unchecked Sendable {
    public let id = "qwen4-35b-a3b-tensorfold"
    public let displayName = "Qwen4 35B-A3B (TensorFold)"
    /// TensorFold's measured 4.3 GiB peak (1536 MB expert cache, 4K context)
    /// plus the state of the default 16K context.
    public let approximateMemoryMB = 4900
    public let supportsToolCalls = true
    public let template: any ModelTemplate = Qwen4Template()

    /// A folder name under Documents or an absolute path; unset: the first
    /// Documents folder whose config.json is a qwen4 model.
    public static let modelDirKey = "tensorFoldModelDir"
    public static let contextKey = "tensorFoldContext"
    public static let expertCacheKey = "tensorFoldExpertCacheMB"
    /// Our tools prompt alone is ~6k tokens, past TensorFold's own 4096.
    static let defaultContext = 16384
    static let defaultExpertCacheMB = 1536
    /// TensorFold's engine RAM besides the expert cache, at 4K context.
    static let engineNeedMB = 2900
    /// KV and QSA state per token past 4K (docs/QWEN4_ON_DEVICE_ENGINES.md);
    /// an estimate until TensorFold's footprint is measured at 16K.
    static let stateBytesPerToken = 22_400
    /// Left free for the rest of the app: ChatSession refuses a turn when
    /// less than this is available.
    static let appHeadroomMB = 700

    private let queue = DispatchQueue(label: "tensorfold.engine", qos: .userInitiated)
    private let lock = NSLock()
    private var state: ModelLoadState = .notLoaded
    private var stateContinuations: [UUID: AsyncStream<ModelLoadState>.Continuation] = [:]
    private var storedStats: GenerationStats?
    private var active: TensorFoldRun?
    /// Touched on `queue` only: the engine is not thread-safe.
    private var session: OpaquePointer?

    public init() {}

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

    private func onEngine<T>(_ work: @escaping () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { cont in
            queue.async { cont.resume(with: Result { try work() }) }
        }
    }

    public func load() async throws {
        set(.loading)
        do {
            let dir = try Self.modelDirectory()
            let defaults = UserDefaults.standard
            let context = defaults.integer(forKey: Self.contextKey) > 0
                ? defaults.integer(forKey: Self.contextKey) : Self.defaultContext
            let requested = defaults.integer(forKey: Self.expertCacheKey) > 0
                ? defaults.integer(forKey: Self.expertCacheKey) : Self.defaultExpertCacheMB
            try await onEngine { [self] in
                if session != nil { return }
                let cacheMB = Self.expertCacheMB(
                    requested: requested, availableMB: Self.availableMB(), context: context)
                Self.applyProfile(expertCacheMB: cacheMB)
                var stats = TFQwen4Stats()
                let s: OpaquePointer? = dir.path.withCString { tf_qwen4_open($0, context, &stats) }
                guard let s else { throw TensorFoldError.loadFailed(Self.errorName(stats)) }
                session = s
            }
            set(.ready)
        } catch {
            set(.failed(error.localizedDescription))
            throw error
        }
    }

    public func unload() async {
        _ = try? await onEngine { [self] in
            if let s = session { tf_qwen4_close(s) }
            session = nil
        }
        set(.notLoaded)
    }

    public func cancelGeneration() {
        lock.withLock { active }?.cancel()
    }

    public func formatTranscript(systemPreamble: String, turns: [ChatTurn]) -> String {
        template.renderTranscript(systemPreamble: systemPreamble, tools: [], turns: turns)
    }

    /// The engine samples with top-k 20 and top-p 0.95 (Qwen4's published
    /// recipe) and takes only the temperature: 1.0 with the model's profile,
    /// else the caller's (<= 0 is greedy).
    public func generate(
        prompt: String, parameters: GenerationParameters
    ) -> AsyncThrowingStream<String, Error> {
        let temperature = Float(parameters.useModelSamplingProfile ? 1.0 : parameters.temperature)
        let maxNew = max(1, parameters.maxTokens)
        return AsyncThrowingStream { continuation in
            let run = TensorFoldRun(continuation: continuation, stops: parameters.stopSequences)
            lock.withLock { active = run }
            continuation.onTermination = { _ in run.cancel() }
            queue.async { [weak self] in
                guard let self else { return continuation.finish() }
                guard let s = self.session else {
                    return continuation.finish(throwing: TensorFoldError.notLoaded)
                }
                // Cancelled while queued behind another turn: skip the prefill.
                if run.isCancelled { return continuation.finish() }
                let started = ProcessInfo.processInfo.systemUptime
                var stats = TFQwen4Stats()
                let user = Unmanaged.passRetained(run).toOpaque()
                let rc = prompt.withCString { p in
                    tf_qwen4_complete(s, p, prompt.utf8.count, maxNew, temperature,
                                      tensorFoldPiece, user, &stats)
                }
                Unmanaged<TensorFoldRun>.fromOpaque(user).release()
                self.record(stats, run: run, rc: rc, maxNew: maxNew, started: started)
                self.lock.withLock { if self.active === run { self.active = nil } }
                if rc != 0 && !run.isCancelled {
                    continuation.finish(throwing: TensorFoldError.turnFailed(Self.errorName(stats)))
                } else {
                    continuation.finish()
                }
            }
        }
    }

    private func record(
        _ s: TFQwen4Stats, run: TensorFoldRun, rc: Int32, maxNew: Int, started: TimeInterval
    ) {
        let total = ProcessInfo.processInfo.systemUptime - started
        let stop: String
        if run.isCancelled { stop = "cancelled" }
        else if rc != 0 { stop = "error:" + Self.errorName(s) }
        else if run.stoppedBySequence { stop = "stop_sequence" }
        else if Int(s.generated) >= maxNew { stop = "max_tokens" }
        else { stop = "eos" }
        let stats = GenerationStats(
            runtime: "tensorfold", modelID: id,
            promptTokens: Int(s.reused_tokens) + Int(s.prompt_tokens),
            reusedTokens: Int(s.reused_tokens),
            prefillSeconds: s.prefill_seconds,
            ttftSeconds: run.firstPiece.map { $0 - started } ?? total,
            outputTokens: Int(s.generated),
            decodeTokensPerSecond: s.decode_tokens_per_second,
            totalSeconds: total,
            peakFootprintMB: MemoryStats.physFootprintMB(),
            stopReason: stop)
        lock.withLock { storedStats = stats }
    }

    /// TensorFold's measured iPhone profile (tensorfold-iphone's
    /// `Qwen4Engine.applyProfile`, tuned on the A18 Pro). A value already in
    /// the launch environment wins, so a run can vary each switch.
    static func applyProfile(expertCacheMB: Int) {
        let profile = [
            ("TF_QWEN4_ROUTED", "1"), ("TF_QWEN4_RESIDENT_Q8", "1"),
            ("TF_QWEN4_GPU_WARM", "1"), ("TF_QWEN4_GPU_WARM_GAP_US", "1000"),
            ("TF_QWEN4_EXPERT_SPLIT", "1"), ("TF_QWEN4_EXPERT_FORECAST_SRC", "1"),
            ("TF_QWEN4_TG32", "3"), ("TF_QWEN4_MOE_SERIAL", "3"), ("TF_QWEN4_MOE_SERIAL_T", "1"),
            ("TF_QWEN4_EXPERT_FORECAST", "2"),
        ]
        for (key, value) in profile { setenv(key, value, 0) }
        setenv("TF_QWEN4_EXPERT_CACHE_MB", String(expertCacheMB), 1)
    }

    /// The requested expert cache, shrunk (in 64 MB steps, at least 128) to
    /// what the process has left after the rest of the engine at `context`
    /// and the app's headroom.
    static func expertCacheMB(requested: Int, availableMB: Int?, context: Int) -> Int {
        guard let availableMB, availableMB > 0 else { return requested }
        let stateMB = max(0, context - 4096) * stateBytesPerToken / 1_048_576
        let fits = max(128, (availableMB - engineNeedMB - stateMB - appHeadroomMB) / 64 * 64)
        return min(requested, fits)
    }

    static func availableMB() -> Int? {
        #if os(iOS)
        return Int(os_proc_available_memory() / 1_048_576)
        #else
        return nil
        #endif
    }

    static func modelDirectory() throws -> URL {
        let fm = FileManager.default
        let docs = fm.urls(for: .documentDirectory, in: .userDomainMask)[0]
        if let raw = UserDefaults.standard.string(forKey: modelDirKey), !raw.isEmpty {
            let url = raw.hasPrefix("/") ? URL(fileURLWithPath: raw) : docs.appendingPathComponent(raw)
            guard isQwen4(url) else { throw TensorFoldError.noModel(url.path) }
            return url
        }
        let kids = (try? fm.contentsOfDirectory(at: docs, includingPropertiesForKeys: nil)) ?? []
        // A ".partial" folder is a copy or download still in progress.
        let found = kids.filter { !$0.lastPathComponent.hasSuffix(".partial") }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
            .first(where: isQwen4)
        guard let found else { throw TensorFoldError.noModel(docs.path) }
        return found
    }

    static func isQwen4(_ dir: URL) -> Bool {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent("config.json")) else { return false }
        return isQwen4Config(data)
    }

    static func isQwen4Config(_ data: Data) -> Bool {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let type = obj["model_type"] as? String else { return false }
        return type.lowercased().hasPrefix("qwen4")
    }

    static func errorName(_ s: TFQwen4Stats) -> String {
        let name = withUnsafeBytes(of: s.error_name) {
            String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self)
        }
        return name.isEmpty ? "unknown" : name
    }
}

/// One generation's sink for the engine's pieces, behind the C callback's
/// `user` pointer.
final class TensorFoldRun: @unchecked Sendable {
    private let continuation: AsyncThrowingStream<String, Error>.Continuation
    private let stops: [String]
    private let longestStop: Int
    private let lock = NSLock()
    private var cancelled = false
    private var tail = ""
    /// Written and read on the engine queue only.
    private(set) var firstPiece: TimeInterval?
    private(set) var stoppedBySequence = false

    init(continuation: AsyncThrowingStream<String, Error>.Continuation, stops: [String]) {
        self.continuation = continuation
        self.stops = stops.filter { !$0.isEmpty }
        longestStop = self.stops.map(\.count).max() ?? 0
    }

    func cancel() { lock.withLock { cancelled = true } }
    var isCancelled: Bool { lock.withLock { cancelled } }

    /// True to stop the turn: cancelled, or a stop sequence ended in this
    /// piece. The piece is yielded first, as LlamaCppProvider does.
    func emit(_ text: String) -> Bool {
        if isCancelled { return true }
        if firstPiece == nil { firstPiece = ProcessInfo.processInfo.systemUptime }
        continuation.yield(text)
        guard longestStop > 0 else { return false }
        tail += text
        if tail.count > longestStop * 4 { tail = String(tail.suffix(longestStop * 2)) }
        if stops.contains(where: { tail.contains($0) }) {
            stoppedBySequence = true
            return true
        }
        return false
    }
}

private let tensorFoldPiece: TFQwen4Piece = { user, utf8, len in
    guard let user, let utf8 else { return 0 }
    let run = Unmanaged<TensorFoldRun>.fromOpaque(user).takeUnretainedValue()
    let text = String(decoding: UnsafeRawBufferPointer(start: utf8, count: len), as: UTF8.self)
    return run.emit(text) ? 1 : 0
}

public enum TensorFoldError: LocalizedError {
    case noModel(String)
    case loadFailed(String)
    case notLoaded
    case turnFailed(String)

    public var errorDescription: String? {
        switch self {
        case .noModel(let path):
            return "No Qwen4 model folder found in \(path). Copy TensorFold's Qwen4-35B-A3B-NVFP4 folder (with config.json) into the app's Documents."
        case .loadFailed(let name): return "TensorFold could not load the model: \(name)"
        case .notLoaded: return "TensorFold has no model loaded"
        case .turnFailed("ContextFull"):
            return "The conversation no longer fits TensorFold's context: start a new chat."
        case .turnFailed(let name): return "TensorFold failed: \(name)"
        }
    }
}
#endif
