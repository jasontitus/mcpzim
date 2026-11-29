// SPDX-License-Identifier: MIT
//
// On-device text-to-speech backends behind a tiny protocol:
//
//   • `Supertonic3TTSService` — Core ML with a fixed-shape INT8
//     VectorEstimator running primarily on the Apple Neural Engine.
//   • `KokoroTTSService` — wraps the `KokoroSwift` SPM package
//     (https://github.com/mlalma/kokoro-ios). Kokoro v1.0 is an 82M-
//     parameter neural TTS that runs on Apple MLX. Loaded fp16 the
//     model sits at ~165 MB resident; voice embeddings are tiny
//     (~0.5 MB each, 16 voices ship in the standard pack). Synthesis
//     runs ~3.3× real-time on iPhone 13 Pro per the upstream README.
//     The user is responsible for placing the model + voices in the
//     app's `Documents/voices/` directory; until they do we transparently
//     fall back to AVSpeechSynthesizer.
//   • `SystemTTSService` — `AVSpeechSynthesizer`. Always available,
//     uses Apple's compact system voices. Quality is significantly
//     lower than Kokoro but it works on day one with no model files.
//
// Both implementations expose a single async `speak(_:)` that
// completes once the utterance has finished playing (or was
// interrupted by `stop()`), so the voice loop can serialize
// "transcribe → think → speak → listen again" without juggling
// delegates.

import AVFoundation
import Foundation
import Darwin
import MCPZimKit

public enum TTSChunkBoundary: Sendable {
    case sentence
    case clause
    case softWrap
    case final
}

/// Pacing metrics captured when a streaming backend schedules one chunk.
/// `gapSeconds` is dead air: how long the player's queue had already been
/// drained (silence) when this chunk became ready to play. `queueAheadSeconds`
/// is the opposite: how much queued audio was still waiting to play, i.e. the
/// safety margin before an underrun. Exactly one of the two is nonzero.
public struct TTSChunkPlaybackMetrics: Sendable {
    /// Duration of the audio scheduled for this chunk (after silence trim).
    public let audioSeconds: Double
    /// Dead air between the previous queued audio draining and this chunk's
    /// playback start (0 when the queue was still busy).
    public let gapSeconds: Double
    /// Queued audio remaining when this chunk was scheduled (0 on underrun).
    public let queueAheadSeconds: Double
    /// Leading+trailing model silence removed before scheduling.
    public let trimmedSeconds: Double

    public init(audioSeconds: Double, gapSeconds: Double,
                queueAheadSeconds: Double, trimmedSeconds: Double) {
        self.audioSeconds = audioSeconds
        self.gapSeconds = gapSeconds
        self.queueAheadSeconds = queueAheadSeconds
        self.trimmedSeconds = trimmedSeconds
    }
}

/// Bring neural TTS PCM up to a consistent spoken-word level before it reaches
/// AVAudioEngine. Both Kokoro and Supertonic can emit substantially quieter
/// native samples than Apple's media route expects. RMS normalization with a
/// peak ceiling raises quiet output without clipping or applying an unsafe,
/// fixed boost to already-loud voices.
enum TTSPlaybackLevel {
    /// Gain to bring the chunk to the target level (1.0 = leave as-is).
    /// One scan pass, no allocation — callers fold the multiply into
    /// their PCM-buffer write so the audio path makes ONE copy per chunk
    /// instead of a normalized intermediate array plus the buffer copy.
    static func gain(for samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 1.0 }
        var sumSquares: Float = 0
        var peak: Float = 0
        for sample in samples {
            sumSquares += sample * sample
            peak = max(peak, abs(sample))
        }
        let rms = (sumSquares / Float(samples.count)).squareRoot()
        guard rms > 0.002, peak > 0 else { return 1.0 }
        let targetRMS: Float = 0.12       // approximately -18 dBFS RMS
        let maximumGain: Float = 4.0      // at most +12 dB
        let desiredGain = min(maximumGain, max(1.0, targetRMS / rms))
        let clippingSafeGain = 0.95 / peak
        let gain = min(desiredGain, clippingSafeGain)
        guard abs(gain - 1.0) > 0.02 else { return 1.0 }
        return gain
    }

}

public protocol TTSService: AnyObject, Sendable {
    var displayName: String { get }
    var isSpeaking: Bool { get }
    /// Approximate steady-state RSS the wrapped engine adds, surfaced
    /// in the model picker / debug pane so the user can budget.
    var approximateMemoryMB: Int { get }
    /// Conservative peak headroom needed while producing one conversational
    /// chunk. The controller uses this for overlap/preparation decisions; it
    /// is deliberately separate from the steady-state UI estimate.
    var peakSynthesisMemoryMB: Int { get }

    /// Optional upper bound for text handed to one streaming synthesis call.
    /// Backends with smaller encoder windows can use this to keep their own
    /// hidden chunkers from creating audible end-of-utterance seams.
    var preferredStreamingChunkCharacters: Int? { get }

    /// Optional lower bound before the controller may split unfinished prose
    /// at a clause or word boundary. A backend that benefits from longer
    /// prosody windows can raise this while still emitting completed short
    /// sentences immediately.
    var preferredStreamingMinimumCharacters: Int? { get }

    /// Speak the given text. Returns when playback ends or was
    /// cancelled. Errors are thrown for genuine failures (model not
    /// found, audio session denied) — silence/empty input is a no-op.
    func speak(_ text: String) async throws

    /// Streaming variant: synthesise + schedule playback, return as
    /// soon as the samples are queued. Subsequent calls keep the
    /// underlying audio engine full, so sentences play back-to-back
    /// without gaps. Callers should `await awaitPlayback()` at the end
    /// of the stream to block until all queued buffers finish.
    /// Default implementation delegates to `speak`.
    func speakChunk(_ text: String) async throws

    /// Streaming entry point with the source boundary that ended this chunk.
    /// Backends may use it to distinguish an artificial word wrap from real
    /// sentence or clause prosody.
    func speakChunk(_ text: String, boundary: TTSChunkBoundary) async throws

    /// Pacing metrics for the most recent `speakChunk` call, consumed once.
    /// Streaming backends that schedule PCM themselves can report per-chunk
    /// audio duration and queue gap so the voice loop can log real dead air
    /// versus real audio length. Default is nil (no metrics available).
    func takeStreamingChunkMetrics() -> TTSChunkPlaybackMetrics?

    /// Block until all previously queued audio has finished playing.
    /// Default is a no-op (most backends are synchronous).
    func awaitPlayback() async
    var playbackFailure: String? { get }

    /// Prepare expensive model/G2P execution before the first conversational
    /// response. Implementations must not play audio. The voice controller
    /// invokes this off the main actor only when memory headroom is healthy.
    func prepareForConversation() async throws

    func stop()
}

public extension TTSService {
    var peakSynthesisMemoryMB: Int { approximateMemoryMB }
    var preferredStreamingChunkCharacters: Int? { nil }
    var preferredStreamingMinimumCharacters: Int? { nil }
    func speakChunk(_ text: String) async throws { try await speak(text) }
    func speakChunk(_ text: String, boundary: TTSChunkBoundary) async throws {
        try await speakChunk(text)
    }
    func takeStreamingChunkMetrics() -> TTSChunkPlaybackMetrics? { nil }
    var playbackFailure: String? { nil }
    func awaitPlayback() async {}
    func prepareForConversation() async throws {}
}

public enum TTSFactory {
    /// Check before allocating Kokoro. Unknown headroom is not permission
    /// to overlap its measured synthesis peak with a loaded language model.
    public static let kokoroPeakMemoryMB = 2_800
    public static func prefersKokoroAutomatically(
        assetsInstalled: Bool, availableMemoryMB: Double,
        thermallyConstrained: Bool
    ) -> Bool {
        assetsInstalled && !thermallyConstrained && availableMemoryMB.isFinite
            && availableMemoryMB >= Double(kokoroPeakMemoryMB) + 700
    }


    /// Automatic prefers installed Kokoro only with healthy live headroom.
    /// Check before constructing the engine; keep explicit choices intact.
    public static func makeBest(voice: String = "af_heart") -> TTSService {
        let preference = TTSBackendPreference.current
        let thermal = ProcessInfo.processInfo.thermalState
        let kokoroSafe = prefersKokoroAutomatically(
            assetsInstalled: KokoroAssets.isDownloaded,
            availableMemoryMB: availableMemoryMB(),
            thermallyConstrained: thermal == .serious || thermal == .critical)
        if preference == .supertonic || (preference != .system && !kokoroSafe) {
            #if canImport(FluidAudio)
            return Supertonic3TTSService(voice: SupertonicVoicePreference.current)
            #endif
        }
        #if canImport(KokoroSwift)
        if (preference == .kokoro || preference == .automatic), kokoroSafe,
           KokoroAssets.isDownloaded,
           let kokoro = try? KokoroTTSService(voice: voice) {
            return kokoro
        }
        #endif
        #if canImport(FluidAudio)
        if preference != .system {
            return Supertonic3TTSService(voice: SupertonicVoicePreference.current)
        }
        #endif
        return SystemTTSService()
    }

    static func availableMemoryMB() -> Double {
        #if os(iOS)
        return Double(os_proc_available_memory()) / (1024 * 1024)
        #else
        // Conservative reclaimable RAM estimate on Mac. Do not count swap
        // or compressed memory as space for a second inference engine.
        var stats = vm_statistics64()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        let status = withUnsafeMutablePointer(to: &stats) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        guard status == KERN_SUCCESS else { return 0 }
        return (Double(stats.free_count) + Double(stats.inactive_count))
            * Double(vm_kernel_page_size) / (1024 * 1024)
        #endif
    }

}

public enum TTSBackendPreference: String, CaseIterable, Sendable {
    case automatic
    case supertonic
    case kokoro
    case system

    private static let key = "tts.backend"

    public var displayName: String {
        switch self {
        case .automatic: return "Automatic (prefer Kokoro)"
        case .supertonic: return "Supertonic 3 (ANE INT8)"
        case .kokoro: return "Kokoro (MLX)"
        case .system: return "System voice"
        }
    }

    public static var current: TTSBackendPreference {
        get {
            guard let raw = UserDefaults.standard.string(forKey: key),
                  let value = TTSBackendPreference(rawValue: raw)
            else { return .automatic }
            return value
        }
        set { UserDefaults.standard.set(newValue.rawValue, forKey: key) }
    }
}

// MARK: - System fallback

public final class SystemTTSService: NSObject, TTSService, @unchecked Sendable {
    public let displayName = "System (AVSpeechSynthesizer)"
    public let approximateMemoryMB = 5
    public private(set) var isSpeaking: Bool = false

    private let synth = AVSpeechSynthesizer()
    public let languageCode: String?
    private var continuation: CheckedContinuation<Void, Never>?

    public init(languageCode: String? = nil) {
        self.languageCode = languageCode
        super.init()
        synth.delegate = self
    }

    /// AVSpeech does its own number/date reading in the voice's language,
    /// and this voice also reads non-English archives, so it gets only the
    /// language-neutral markdown/link/citation cleanup.
    static func spokenText(_ text: String) -> String {
        SpeechTextNormalizer.normalize(text, for: .system)
    }

    public func speak(_ text: String) async throws {
        let trimmed = Self.spokenText(text)
        guard !trimmed.isEmpty else { return }
        // Resolve the host language voice; AVSpeechUtterance picks the
        // user's default voice when this is nil.
        let utt = AVSpeechUtterance(string: trimmed)
        utt.voice = AVSpeechSynthesisVoice(
            language: languageCode ?? AVSpeechSynthesisVoice.currentLanguageCode())
            ?? AVSpeechSynthesisVoice(language: "en-US")
        utt.rate = AVSpeechUtteranceDefaultSpeechRate
        utt.pitchMultiplier = 1.0
        await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
            self.continuation = cont
            self.isSpeaking = true
            self.synth.speak(utt)
        }
    }

    public func stop() {
        guard isSpeaking else { return }
        synth.stopSpeaking(at: .immediate)
    }
}

extension SystemTTSService: AVSpeechSynthesizerDelegate {
    public func speechSynthesizer(_: AVSpeechSynthesizer, didFinish _: AVSpeechUtterance) {
        finishContinuation()
    }
    public func speechSynthesizer(_: AVSpeechSynthesizer, didCancel _: AVSpeechUtterance) {
        finishContinuation()
    }
    private func finishContinuation() {
        isSpeaking = false
        continuation?.resume()
        continuation = nil
    }
}

// MARK: - Kokoro (optional)

#if canImport(KokoroSwift)
import KokoroSwift
import MLX
import MLXUtilsLibrary

/// Wraps the upstream `KokoroTTS` engine (MLX, on-device). Model
/// weights + voice-embedding pack live at the paths defined in
/// `KokoroAssets`. API shape mirrors the working CastCircle port
/// (https://github.com/jasontitus/CastCircle) — call
/// `KokoroTTS.generateAudio(voice:language:text:speed:)` with a
/// specific voice embedding (MLXArray pulled from `voices.npz`)
/// and feed the resulting Float32 PCM through `AVAudioEngine`.
public final class KokoroTTSService: NSObject, TTSService, @unchecked Sendable {
    public let displayName = "Kokoro v1.0 (MLX, on-device)"
    /// Weight-storage planning estimate, not a bound on runtime footprint.
    /// Inference intermediates and Metal allocations are substantially larger;
    /// admission uses peakSynthesisMemoryMB instead.
    public let approximateMemoryMB = 360
    /// Retain the conservative pre-optimization admission allowance until the
    /// bounded vocoder has been measured alongside Bonsai on a physical phone.
    public let peakSynthesisMemoryMB = TTSFactory.kokoroPeakMemoryMB
    #if os(macOS)
    /// Mac has enough memory and substantially faster MLX execution to give
    /// Kokoro a full prosody window. This avoids turning commas in a long
    /// sentence into separate, sentence-like utterances. Keep a margin below
    /// Kokoro's internal 400-character/510-phoneme safety cap because text
    /// normalization can expand numbers and abbreviations.
    public let preferredStreamingChunkCharacters: Int? = 360
    public let preferredStreamingMinimumCharacters: Int? = 180
    #else
    /// iPhone retains the controller's conservative 112/56-character window:
    /// Kokoro's measured synthesis transient is large enough that increasing
    /// it should be benchmarked on-device before changing this.
    public let preferredStreamingChunkCharacters: Int? = nil
    public let preferredStreamingMinimumCharacters: Int? = nil
    #endif
    public var isSpeaking: Bool {
        withLockedState { speaking in speaking }
    }

    /// Supported picker voices; `voiceName` selects one immutable embedding
    /// from the installed pack, whose contents may vary by asset revision.
    public static let availableVoices: [String] = [
        "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica",
        "af_kore", "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
        "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
        "am_michael", "am_onyx", "am_puck",
        "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
        "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    ]

    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let kokoro: KokoroTTS
    // A service's voice is immutable. Retaining the entire pack kept every
    // unused embedding alive for the duration of a conversation.
    private let voiceEmbedding: MLXArray
    public let voiceName: String
    private let stateLock = NSLock()
    private var speaking = false
    private var stopFlag = false
    private var playbackWaiters: [UUID: CheckedContinuation<Void, Never>] = [:]
    private var isPrepared = false

    private func withLockedState<T>(_ body: (Bool) -> T) -> T {
        stateLock.lock()
        defer { stateLock.unlock() }
        return body(speaking)
    }

    private func beginSpeaking() {
        stateLock.lock()
        stopFlag = false
        speaking = true
        stateLock.unlock()
    }

    private func finishSpeaking() {
        stateLock.lock()
        speaking = false
        stateLock.unlock()
    }

    private var shouldStop: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return stopFlag
    }

    /// Wait for a tail buffer without allowing `stop()` to strand the
    /// continuation. Registration and scheduling share the state lock so a
    /// concurrent stop either sees and resumes this waiter or happens first
    /// and prevents the buffer from being queued.
    private func scheduleAndAwaitPlayback(of buffer: AVAudioPCMBuffer) async {
        let id = UUID()
        // A stopped engine (AirPods out, Bluetooth drop, a call, backgrounding)
        // never delivers the played-back callback, so this await — and the
        // voice loop's awaitPlayback() — hung in SPEAKING with the mic never
        // re-armed. Release the waiter once the engine is no longer running.
        // (Supertonic got the equivalent deadline in the 2026-09-07 review.)
        let watchdog = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 500_000_000)
                self?.releaseWaiterIfEngineStopped(id)
            }
        }
        defer { watchdog.cancel() }
        await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
            stateLock.lock()
            guard !stopFlag else {
                stateLock.unlock()
                continuation.resume()
                return
            }
            playbackWaiters[id] = continuation
            player.scheduleBuffer(buffer, at: nil, options: [],
                                  completionCallbackType: .dataPlayedBack) { [self] _ in
                stateLock.lock()
                let waiter = playbackWaiters.removeValue(forKey: id)
                stateLock.unlock()
                waiter?.resume()
            }
            if !player.isPlaying { player.play() }
            stateLock.unlock()
        }
    }

    /// Synchronous so the lock is never taken from an async context.
    private func releaseWaiterIfEngineStopped(_ id: UUID) {
        stateLock.lock()
        let waiter = engine.isRunning ? nil : playbackWaiters.removeValue(forKey: id)
        stateLock.unlock()
        waiter?.resume()
    }

    @discardableResult
    private func scheduleForPlayback(_ buffer: AVAudioPCMBuffer) -> Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard !stopFlag else { return false }
        player.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
        if !player.isPlaying { player.play() }
        return true
    }

    /// Kokoro's synchronous MLX graph execution can take seconds for a long
    /// clause. Keep that work off the caller's actor so the app remains
    /// responsive while synthesis is running.
    private func synthesizeOffMain(_ text: String) async throws -> [Float] {
        try await Task.detached(priority: .userInitiated) { [self] in
            let language: Language = voiceName.hasPrefix("a") ? .enUS : .enGB
            let (samples, _) = try kokoro.generateAudio(
                voice: voiceEmbedding, language: language, text: text, speed: 1.0
            )
            Memory.clearCache()
            return samples
        }.value
    }

    public init(voice: String = "af_heart") throws {
        let modelURL = KokoroAssets.localURL(
            for: KokoroAssets.downloads.first { $0.filename == "kokoro-v1_0.safetensors" }!
        )
        let voicesURL = KokoroAssets.localURL(
            for: KokoroAssets.downloads.first { $0.filename == "voices.npz" }!
        )
        guard FileManager.default.fileExists(atPath: modelURL.path) else {
            throw TTSError.modelMissing("kokoro-v1_0.safetensors missing; download the Kokoro voice first.")
        }
        guard FileManager.default.fileExists(atPath: voicesURL.path) else {
            throw TTSError.modelMissing("voices.npz missing; download the Kokoro voice first.")
        }
        // Reuse (or join) the model the voice controller started loading
        // while the user was still speaking; never load a second copy.
        let loaded = try KokoroSharedModel.shared.load(modelURL: modelURL, voicesURL: voicesURL)
        self.kokoro = loaded.kokoro
        guard let embedding = loaded.voices[voice + ".npy"] else {
            throw TTSError.synthesisFailed("Voice '\(voice)' not present in voices.npz.")
        }
        self.voiceEmbedding = embedding
        self.voiceName = voice
        super.init()
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode,
                       format: AVAudioFormat(standardFormatWithSampleRate: 24_000, channels: 1))
        player.volume = 1.0
        engine.mainMixerNode.outputVolume = 1.0
    }

    /// Exercise G2P plus the length-dependent Kokoro graph with a realistic
    /// first-clause shape, then discard the samples. This moves MLX's first
    /// execution cost into the listening window rather than the first answer.
    public func prepareForConversation() async throws {
        guard !isPrepared else { return }
        // Joins a warm-up already running on the shared model (started at
        // the user's first recognized words) instead of racing it on MLX.
        try await KokoroSharedModel.shared.warm(voice: voiceName)
        isPrepared = true
    }

    /// Load and warm Kokoro's model while the user is still speaking. Touches
    /// no audio engine (creating one during capture has silenced the mic), so
    /// it is safe to overlap capture; the service built after submission
    /// reuses this model and its warm graph.
    public static func warmSharedModelForUpcomingReply(voice: String) async throws {
        let modelURL = KokoroAssets.localURL(
            for: KokoroAssets.downloads.first { $0.filename == "kokoro-v1_0.safetensors" }!)
        let voicesURL = KokoroAssets.localURL(
            for: KokoroAssets.downloads.first { $0.filename == "voices.npz" }!)
        _ = try KokoroSharedModel.shared.load(modelURL: modelURL, voicesURL: voicesURL)
        try await KokoroSharedModel.shared.warm(voice: voice)
    }

    /// Drop the shared model when voice chat ends so its memory is returned,
    /// matching the old per-session lifetime.
    public static func releaseSharedModel() {
        KokoroSharedModel.shared.release()
    }

    #if DEBUG
    func synthesizeWithoutPlayback(_ text: String) async throws -> (sampleCount: Int, audioSeconds: Double) {
        let samples = try await synthesizeOffMain(Self.prepForTTS(text))
        return (samples.count, Double(samples.count) / 24_000)
    }
    #endif

    /// Render through the same normalization, G2P, voice, and chunking path
    /// used by `speakChunk`, but return PCM instead of scheduling playback.
    /// The isolated Mac benchmark uses this to produce an audible reference
    /// file without capturing or resampling system audio.
    func renderForBenchmark(_ text: String) throws -> (samples: [Float], sampleRate: Int) {
        let raw = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return ([], 24_000) }
        let language: Language = voiceName.hasPrefix("a") ? .enUS : .enGB
        let chunks = Self.chunkForTTS(Self.prepForTTS(raw))
        var combined: [Float] = []
        for chunk in chunks {
            let (samples, tokens) = try kokoro.generateAudio(
                voice: voiceEmbedding, language: language, text: chunk, speed: 1.0
            )
            if ProcessInfo.processInfo.environment["MCPZIM_TTS_TRACE_PHONEMES"] == "1",
               let tokens {
                let trace = tokens.map { token in
                    "\(token.text)=\(token.phonemes ?? "∅")"
                }.joined(separator: " | ")
                FileHandle.standardError.write(
                    Data(("[KokoroG2P] \(trace)\n").utf8))
            }
            combined.append(contentsOf: samples)
            Memory.clearCache()
        }
        return (combined, 24_000)
    }

    public func speak(_ text: String) async throws {
        let raw = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return }
        // Cap total TTS input. A full PA→SF turn-by-turn is 2–3 KB of
        // text, which Kokoro can handle chunk-by-chunk but whose MLX
        // transient allocations — stacked on top of Gemma's retained
        // pool — push past the 6144 MB per-process cap on iPhone 17
        // Pro Max. Trim at 1200 chars (~60 s of speech); the full text
        // stays visible in the chat log.
        let trimmed: String
        if raw.count > 1200 {
            let cutoff = raw.index(raw.startIndex, offsetBy: 1200)
            trimmed = String(raw[..<cutoff]) + " … the rest is in the chat log."
        } else {
            trimmed = raw
        }
        beginSpeaking()
        defer { finishSpeaking() }

        // Kokoro caps each utterance at 510 phoneme tokens. Normalise
        // the text first (Kokoro's G2P mangles things like `(unnamed
        // road)` and `CA 82`), then split into sentence-ish chunks, and
        // synthesise chunk N+1 while chunk N is already queued on the
        // player so `AVAudioPlayerNode`'s FIFO plays them back-to-back
        // without the audible gap you'd get by awaiting each chunk's
        // playback before synthesising the next.
        let cleaned = Self.prepForTTS(trimmed)
        guard !cleaned.isEmpty else { return }
        let chunks = Self.chunkForTTS(cleaned)
        if !engine.isRunning { try engine.start() }
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                   sampleRate: 24_000, channels: 1, interleaved: false)!
        let lastIdx = chunks.count - 1
        for (i, chunk) in chunks.enumerated() {
            if shouldStop { break }
            let nativeSamples = try await synthesizeOffMain(chunk)
            if shouldStop { break }
            // Gain applied during the buffer copy — one pass, no
            // normalized intermediate array per chunk.
            let gain = TTSPlaybackLevel.gain(for: nativeSamples)
            guard !nativeSamples.isEmpty else { continue }
            guard let buf = AVAudioPCMBuffer(pcmFormat: format,
                                             frameCapacity: AVAudioFrameCount(nativeSamples.count)) else {
                throw TTSError.synthesisFailed("Could not allocate PCM buffer.")
            }
            buf.frameLength = AVAudioFrameCount(nativeSamples.count)
            if let dst = buf.floatChannelData?[0] {
                nativeSamples.withUnsafeBufferPointer { src in
                    if gain == 1.0 {
                        dst.update(from: src.baseAddress!, count: nativeSamples.count)
                    } else {
                        for j in 0..<nativeSamples.count { dst[j] = src[j] * gain }
                    }
                }
            }
            if i == lastIdx {
                // Only wait on the tail buffer — the earlier ones are
                // queued and will play seamlessly.
                await scheduleAndAwaitPlayback(of: buf)
            } else {
                guard scheduleForPlayback(buf) else { break }
            }
        }
    }

    /// Streaming entry point: synthesise `text` and queue it on the
    /// player, but do NOT wait for playback. Next sentence can then
    /// start synthesising immediately; AVAudioPlayerNode keeps playing
    /// queued buffers in order so the listener hears seamless speech.
    public func speakChunk(_ text: String) async throws {
        let raw = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !raw.isEmpty else { return }
        let cleaned = Self.prepForTTS(raw)
        // A chunk can normalize to nothing (a lone markdown marker).
        guard !cleaned.isEmpty else { return }
        beginSpeaking()
        let subChunks = Self.chunkForTTS(cleaned)
        if !engine.isRunning { try engine.start() }
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                   sampleRate: 24_000, channels: 1, interleaved: false)!
        for sub in subChunks {
            if shouldStop { break }
            let nativeSamples = try await synthesizeOffMain(sub)
            if shouldStop { break }
            // Gain applied during the buffer copy — one pass, no
            // normalized intermediate array per chunk.
            let gain = TTSPlaybackLevel.gain(for: nativeSamples)
            guard !nativeSamples.isEmpty else { continue }
            guard let buf = AVAudioPCMBuffer(pcmFormat: format,
                                             frameCapacity: AVAudioFrameCount(nativeSamples.count)) else {
                throw TTSError.synthesisFailed("Could not allocate PCM buffer.")
            }
            buf.frameLength = AVAudioFrameCount(nativeSamples.count)
            if let dst = buf.floatChannelData?[0] {
                nativeSamples.withUnsafeBufferPointer { src in
                    if gain == 1.0 {
                        dst.update(from: src.baseAddress!, count: nativeSamples.count)
                    } else {
                        for j in 0..<nativeSamples.count { dst[j] = src[j] * gain }
                    }
                }
            }
            guard scheduleForPlayback(buf) else { break }
        }
    }

    /// Block until the player's queue is drained.
    public func awaitPlayback() async {
        // Schedule an empty "marker" buffer at the tail of the queue —
        // its completion fires when all prior buffers have played.
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32,
                                   sampleRate: 24_000, channels: 1, interleaved: false)!
        guard let marker = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1) else { return }
        marker.frameLength = 1
        marker.floatChannelData?[0][0] = 0
        await scheduleAndAwaitPlayback(of: marker)
        finishSpeaking()
    }

    /// Normalise text before it reaches Kokoro's G2P. Every speech path
    /// (`speak`, `speakChunk`, warm-up, benchmark render) calls this; the
    /// rules live in MCPZimKit's `SpeechTextNormalizer` so they are unit
    /// tested and shared with Supertonic and the system voice.
    static func prepForTTS(_ s: String) -> String {
        SpeechTextNormalizer.normalize(s, for: .kokoro)
    }

    /// Split a reply into ≤~400-character chunks at sentence boundaries.
    /// 400 chars stays comfortably below Kokoro's 510-phoneme cap even
    /// for phoneme-dense material. Falls back to soft-wrapping at
    /// commas / whitespace if a single "sentence" is still too long.
    static func chunkForTTS(_ text: String, limit: Int = 400) -> [String] {
        if text.count <= limit { return [text] }
        var out: [String] = []
        var current = ""
        // Split while keeping the terminator attached.
        var buf = ""
        for ch in text {
            buf.append(ch)
            if ".!?".contains(ch) {
                if current.count + buf.count > limit, !current.isEmpty {
                    out.append(current.trimmingCharacters(in: .whitespaces))
                    current = ""
                }
                current.append(buf)
                buf = ""
            }
        }
        if !buf.isEmpty { current.append(buf) }
        if !current.isEmpty { out.append(current.trimmingCharacters(in: .whitespaces)) }
        // Any chunk still over the cap gets soft-wrapped at commas/spaces.
        return out.flatMap { chunk -> [String] in
            guard chunk.count > limit else { return [chunk] }
            var pieces: [String] = []
            var piece = ""
            for part in chunk.split(separator: ",", omittingEmptySubsequences: false) {
                let candidate = piece.isEmpty ? String(part) : piece + "," + String(part)
                if candidate.count > limit, !piece.isEmpty {
                    pieces.append(piece.trimmingCharacters(in: .whitespaces))
                    piece = String(part)
                } else {
                    piece = candidate
                }
            }
            if !piece.isEmpty { pieces.append(piece.trimmingCharacters(in: .whitespaces)) }
            return pieces
        }
    }

    public func stop() {
        stateLock.lock()
        guard speaking || !playbackWaiters.isEmpty else {
            stateLock.unlock()
            return
        }
        stopFlag = true
        speaking = false
        let waiters = Array(playbackWaiters.values)
        playbackWaiters.removeAll(keepingCapacity: true)
        player.stop()
        stateLock.unlock()
        for waiter in waiters { waiter.resume() }
    }
}

/// One Kokoro model per voice session, shared between the early warm-up and
/// the playback service. Loading is single-flight (a second caller waits for
/// the in-progress load instead of loading another ~360 MB copy) and the
/// warm-up synthesis is single-flight per voice, so it never runs
/// concurrently with itself on the same MLX graph.
final class KokoroSharedModel: @unchecked Sendable {
    static let shared = KokoroSharedModel()

    private let condition = NSCondition()
    private var loading = false
    private var model: (kokoro: KokoroTTS, voices: [String: MLXArray])?
    private var generation = 0
    private var warmedVoices: Set<String> = []
    private var warmTasks: [String: Task<Void, Error>] = [:]

    func load(modelURL: URL, voicesURL: URL) throws -> (kokoro: KokoroTTS, voices: [String: MLXArray]) {
        condition.lock()
        while loading { condition.wait() }
        if let model { condition.unlock(); return model }
        loading = true
        let loadGeneration = generation
        condition.unlock()

        let result = Result { () throws -> (kokoro: KokoroTTS, voices: [String: MLXArray]) in
            let kokoro = try KokoroTTS(modelPath: modelURL)
            // `isPacked: true` matches the voices.npz we download from the
            // KokoroTestApp repo; MLXUtilsLibrary requires it explicitly.
            guard let voices = NpyzReader.read(fileFromPath: voicesURL, isPacked: true),
                  !voices.isEmpty else {
                throw TTSError.synthesisFailed("voices.npz could not be parsed.")
            }
            return (kokoro, voices)
        }

        condition.lock()
        loading = false
        // A release() during the load means voice chat ended: hand the
        // caller its copy but do not keep it cached.
        if case .success(let loaded) = result, generation == loadGeneration {
            model = loaded
        }
        condition.broadcast()
        condition.unlock()
        return try result.get()
    }

    func warm(voice: String) async throws {
        guard let task = try warmTask(for: voice) else { return }
        defer { finishWarm(voice: voice, task: task) }
        try await task.value
    }

    /// The shared warm-up for `voice`: nil when already warm, otherwise the
    /// in-flight task (joined) or a newly started one.
    private func warmTask(for voice: String) throws -> Task<Void, Error>? {
        condition.lock()
        defer { condition.unlock() }
        if warmedVoices.contains(voice) { return nil }
        if let existing = warmTasks[voice] { return existing }
        guard let model else { throw TTSError.synthesisFailed("Kokoro model is not loaded.") }
        let warmGeneration = generation
        let task = Task.detached(priority: .utility) { [self] in
            guard let embedding = model.voices[voice + ".npy"] else {
                throw TTSError.synthesisFailed("Voice '\(voice)' not present in voices.npz.")
            }
            let language: Language = voice.hasPrefix("a") ? .enUS : .enGB
            let phrase = KokoroTTSService.prepForTTS(
                "Preparing a natural voice to answer the next question clearly.")
            let (samples, _) = try model.kokoro.generateAudio(
                voice: embedding, language: language, text: phrase, speed: 1.0)
            Memory.clearCache()
            guard !samples.isEmpty else {
                throw TTSError.synthesisFailed("Kokoro preparation produced no audio.")
            }
            markWarmed(voice: voice, generation: warmGeneration)
        }
        warmTasks[voice] = task
        return task
    }

    private func markWarmed(voice: String, generation warmGeneration: Int) {
        condition.lock()
        if generation == warmGeneration { warmedVoices.insert(voice) }
        condition.unlock()
    }

    private func finishWarm(voice: String, task: Task<Void, Error>) {
        condition.lock()
        if warmTasks[voice] == task { warmTasks[voice] = nil }
        condition.unlock()
    }

    func release() {
        condition.lock()
        generation += 1
        model = nil
        warmedVoices.removeAll()
        warmTasks.removeAll()
        condition.unlock()
    }
}

#endif // canImport(KokoroSwift)

public enum TTSError: LocalizedError {
    case modelMissing(String)
    case synthesisFailed(String)
    public var errorDescription: String? {
        switch self {
        case .modelMissing(let s): return s
        case .synthesisFailed(let s): return s
        }
    }
}
