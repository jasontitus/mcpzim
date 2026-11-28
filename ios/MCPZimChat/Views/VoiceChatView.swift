// SPDX-License-Identifier: MIT
//
// Compact voice-chat UI. Renders as a single-row bar at the bottom of
// the chat — left: state icon (mic / ellipsis / speaker / error),
// middle: live transcript or status, right: End button. All
// orchestration lives in `VoiceChatController`.

import MCPZimKit
import SwiftUI

struct VoiceChatView: View {
    @Environment(ChatSession.self) private var session
    @Environment(\.dismiss) private var dismiss
    @State private var controller: VoiceChatController?

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            // Error texts say "tap the microphone again", but nothing was
            // tappable: every error needed End + reopen. The icon restarts
            // the session from idle or error (stop() first for a clean
            // teardown that drops a TTS instance holding a stale error).
            Button {
                controller?.stop()
                controller?.toggle()
            } label: {
                stateIcon
            }
            .buttonStyle(.plain)
            // .disabled, not just hit-testing: VoiceOver's activate action
            // would otherwise restart the session mid-turn.
            .disabled(!canRestart)
            .accessibilityLabel(canRestart ? "Restart voice chat" : "Voice chat status")
            VStack(alignment: .leading, spacing: 2) {
              Text(previewText)
                .font(.footnote)
                .lineLimit(2)
                .textSelection(.enabled)
                .foregroundStyle(.primary)
              Text(controller?.activeVoiceName ?? "Selecting voice…")
                .font(.caption2).foregroundStyle(.secondary).lineLimit(1)
              if let reason = controller?.voiceFallbackReason {
                  Text(reason).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
              }
            }
                .frame(maxWidth: .infinity, alignment: .leading)
            if case .error(let message) = state {
                // Keep the action in the row: the compact sheet is only
                // 72 points tall, so another text row can be clipped.
                Button { copyMessage(message) } label: {
                    Label("Copy error", systemImage: "doc.on.doc")
                        .labelStyle(.iconOnly)
                }
                .buttonStyle(.bordered)
            }
            if canInterrupt {
                Button("Interrupt") {
                    controller?.interruptAndListen()
                }
                .font(.caption.weight(.semibold))
                .buttonStyle(.bordered)
                .controlSize(.small)
                .accessibilityLabel("Interrupt response and listen")
            }
            endButton
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .frame(maxWidth: .infinity)
        .task {
            if controller == nil {
                let c = VoiceChatController(session: session)
                controller = c
                await c.start()
            }
        }
        .onDisappear {
            controller?.stop()
        }
    }

    // MARK: - Subviews

    @ViewBuilder
    private var stateIcon: some View {
        // Tiny colored dot-sized icon — blue/yellow/green/red flags
        // the state without taking vertical space.
        Image(systemName: iconName)
            .font(.system(size: 14, weight: .semibold))
            .foregroundStyle(iconColor)
            .frame(width: 20, height: 20)
            .symbolEffect(.pulse, options: .repeating, value: isThinking)
    }

    private var endButton: some View {
        Button {
            controller?.stop()
            dismiss()
        } label: {
            Image(systemName: "xmark.circle.fill")
                .font(.title2)
                .foregroundStyle(.secondary)
        }
        .buttonStyle(.plain)
        .accessibilityLabel("End voice chat")
    }

    // MARK: - Derived state

    private var state: VoiceChatController.State { controller?.state ?? .idle }


    private var isListening: Bool {
        if case .listening = state { return true } else { return false }
    }
    private var isStarting: Bool {
        if case .starting = state { return true } else { return false }
    }
    private var isThinking: Bool {
        if case .thinking = state { return true } else { return false }
    }
    private var canRestart: Bool {
        switch state {
        case .idle, .error: return true
        default: return false
        }
    }
    private var canInterrupt: Bool {
        switch state {
        case .thinking, .speaking: return true
        default: return false
        }
    }

    private var iconName: String {
        switch state {
        case .starting:  return "waveform.badge.mic"
        case .listening: return "waveform"
        case .thinking:  return "ellipsis"
        case .speaking:  return "speaker.wave.2.fill"
        case .error:     return "exclamationmark.triangle.fill"
        case .idle:      return "mic.slash.fill"
        }
    }

    private var iconColor: Color {
        switch state {
        case .starting:  return .orange
        case .listening: return .accentColor
        case .thinking:  return .yellow
        case .speaking:  return .green
        case .error:     return .red
        case .idle:      return .gray
        }
    }

    private var statusText: String {
        switch state {
        case .idle:           return "IDLE"
        case .starting:       return "STARTING"
        case .listening:      return "LISTENING"
        case .thinking:       return "THINKING"
        case .speaking:       return "SPEAKING"
        case .error:          return "ERROR"
        }
    }

    /// The cards in the chat are equally available by voice. Surface the
    /// current vocabulary in the listening bar so hands-free mode does not
    /// look like a separate, less capable product.
    private var voiceSuggestionHint: String {
        guard session.messages.last?.role == .assistant,
              let suggestions = session.messages.last?.suggestions,
              let cue = ConversationSuggestionSelection.voiceCue(suggestions)
        else {
            return "Try “find me a topic” or “explore around me.”"
        }
        return cue
    }

    /// What to show in the big text field next to the icon. During
    /// listening we echo the recognized partial; in other states we
    /// show a short status or the last error.
    private var previewText: String {
        if case .error(let msg) = state { return msg }
        let live = controller?.liveTranscript ?? ""
        if isStarting { return "Preparing microphone…" }
        if isListening {
            if !live.isEmpty { return live }
            let level = controller?.inputLevel ?? 0
            return level >= (controller?.silenceThreshold ?? 0.02)
                ? "Hearing you…"
                : voiceSuggestionHint
        }
        if isThinking { return live.isEmpty ? "…" : live }
        if case .speaking = state { return "Playing reply…" }
        return "Tap to start."
    }
}

#Preview {
    VoiceChatView().environment(ChatSession(autoLoadOnInit: false))
}
