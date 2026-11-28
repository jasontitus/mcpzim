# MCPZim Chat (iOS)

A minimal SwiftUI chat app that:

- Runs a local LLM on-device (Gemma 4 via [Swift-Gemma4-Core](https://github.com/yejingyang8963-byte/Swift-gemma4-core);
  the `ModelProvider` protocol accepts any other Swift-native model as an
  alternative).
- Opens a folder of ZIM files (Wikipedia, mdwiki, streetzim) through
  `CoreKiwix.xcframework` and exposes them as tools via
  [`swift/MCPZimKit`](../swift).
- Detects `<tool_call>` blocks in the model's output stream, runs the tool
  in-process through `MCPToolAdapter`, and feeds the JSON result back to the
  model on the next decoding pass — so *"give me a driving route from Boston
  Common to Fenway Park"* triggers a real A* run over the loaded streetzim
  graph and the answer is rendered as turn-by-turn directions with a
  collapsible tool trace.

```
┌────────────┐   draft    ┌───────────────────┐  <tool_call>   ┌─────────────────┐
│ ChatView   ├──────────▶ │ ChatSession       ├──────────────▶ │ MCPToolAdapter  │
│ (SwiftUI)  │ ◀──────────│ (tool-aware loop) │ ◀──────────────│ ZimService      │
└────────────┘  tokens    └──────┬────────────┘  JSON result   └─────┬───────────┘
                                 │                                   │
                                 ▼                                   ▼
                          ModelProvider                        ZimReader(s)
                          (Gemma 4 / Mock)                     (LibzimReader)
```

## Prerequisites

- macOS with Xcode 26 (the app targets iOS 18 / macOS 15; see
  `ios/project.yml`).
- An Apple Developer account (free is fine for sideloading to your own
  device; TestFlight/App Store distribution needs a paid account).
- An iPhone with enough RAM for the chosen model (the shipping LFM2.5 IQ3_XS
  peaks around 3.6 GB). The simulator works for UI development with the
  `MockProvider`.
- [XcodeGen](https://github.com/yonaskolb/XcodeGen): `brew install xcodegen`.

## One-time setup

Follow [`HOW_TO_BUILD.md`](../HOW_TO_BUILD.md): *First-time setup after a
fresh clone*, *Firebase config* (the gitignored `GoogleService-Info*.plist`
files), and *Metal Toolchain*. Two artifacts are not in git and must be put in
place before the first build:

- `CoreKiwix.xcframework` in `ios/MCPZimChat/Frameworks/` — download the
  release from [kiwix-build](https://github.com/kiwix/kiwix-build/releases)
  (see the note in `.gitignore`). `project.yml` already links it.
- The llama.cpp xcframework, as described in *First-time setup after a fresh
  clone*.

Then:

```sh
cd ios
xcodegen generate          # produces MCPZimChat.xcodeproj from project.yml
open MCPZimChat.xcodeproj
```

### 3. Sign

Open the project, select the `MCPZimChat` target → *Signing & Capabilities*
→ set your Team. (Or set `DEVELOPMENT_TEAM` in `project.yml` and regenerate.)

For the exact signed Mac and iPhone CLI build, verification, launch, and
deployment commands, use [`docs/SIGNED_APP_BUILDS.md`](../docs/SIGNED_APP_BUILDS.md).
Do not launch a Mac build or deploy an iPhone build until
`scripts/verify-app-signature.sh` passes.

## Adding ZIM files

The app enumerates `.zim` files in its own Documents folder. To get files in:

1. Plug in your device, open Finder → *[device name]* → *Files* → drop
   the ZIMs into `MCPZimChat`.
2. Or use the **Add ZIM** button inside the app to pick a file from
   Files.app (via the document picker — the picker copies the file into the
   app sandbox).

The app scans Documents automatically on launch.

## Running

- First launch, pick **Gemma 4 4B (4-bit)** from the model menu and tap
  *Load model*. The first load downloads ~1.5 GB of weights from HuggingFace
  (this is the HF Hub download built into `mlx-swift-lm`; subsequent launches
  are instant).
- Ask things like:
  - *"What's in my library?"* → calls `list_libraries`.
  - *"What is aspirin used for?"* → `search` + `get_article` against mdwiki.
  - *"Plan a driving route from Boston Common to Fenway Park"* → `geocode` +
    `plan_driving_route` against the loaded streetzim ZIM.

Tool calls show up as collapsible chips under the assistant's message so you
can see exactly what the model asked and what came back.

## Voice chat

Tap the mic icon in the composer to enter hands-free mode. The loop is
all on-device:

- **STT** — Apple `SpeechAnalyzer` (iOS 26 / macOS 26+; same engine
  behind Live Captions and Dictation), with `SFSpeechRecognizer`
  (`requiresOnDeviceRecognition = true`) as the iOS 17+/macOS 14+
  fallback. App overhead: ~50–100 MB RSS for the streaming session;
  weights are owned by the OS.
- **TTS** — neural voices (Kokoro, linked via `project.yml`, and
  Supertonic) when their models are installed — download them in Settings
  or receive them over Nearby Sharing — with `AVSpeechSynthesizer` (system
  voices, ~5 MB) as the always-available fallback. `TTSFactory.makeBest()`
  picks the best voice that fits the current memory headroom. Steady-state Kokoro RSS ≈ 220 MB; synth runs
  ~3.3× real-time on iPhone 13 Pro.

End-to-end memory delta with neural TTS enabled: roughly
**+250–350 MB** on top of the LLM. Without Kokoro the voice mode adds
only ~80 MB.

The first time you tap the mic you'll be asked for microphone and
speech-recognition permission. Both are required.

### Correcting the source by voice

An explicit Wikipedia source instruction overrides the current discussion and
all location/StreetZIM routing. The app opens the named article, prepares all
of its sections, and answers the requested facet from that article. Useful
forms include:

- *"What does the Santa Rosa, California Wikipedia article say about the 1906 earthquake?"*
- *"Search the Santa Rosa, California Wikipedia article for the 1906 earthquake."*
- *"Use the Santa Rosa, California Wikipedia article as the source."*
- *"Use Wikipedia, not StreetZIM, for that."* — reuses the current article.

If no offline Wikipedia ZIM is enabled, the command fails explicitly instead
of falling back to StreetZIM.

## Mock model for UI work

Select **Mock (scripted)** from the model menu to develop layout / tool-call
rendering without loading Gemma. The mock emits canned `<tool_call>` blocks
for a couple of prompts so the tool loop still exercises end-to-end.

## Troubleshooting

- **"CoreKiwix.xcframework is not linked"** — you haven't dropped the
  xcframework into `Frameworks/` yet. The app still runs but can't open
  `.zim` files.
- **Memory warnings when loading Gemma + a large streetzim graph** —
  streetzim graphs for a whole US state can be 100–200 MB. Gemma 4 takes
  ~400 MB steady-state. That's fine on a 6 GB+ device; on older hardware,
  either use a smaller streetzim extract or switch to a Gemma 4 smaller
  variant.
- **Sandboxed filesystem** — the document picker imports files into the
  app's own Documents dir rather than referring to the user-selected
  location. This is intentional — once imported, the ZIM is addressable by
  a stable URL the app can re-open across launches.

## Extending

Add another model by conforming to `ModelProvider` (see
`Providers/ModelProvider.swift`). Drop an instance into
`ChatSession.init()`'s `self.models = [...]` list. The picker and the chat
loop work against the protocol, no view changes needed.
