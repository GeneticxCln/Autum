<p align="center">
  <img src="assets/autum-personas-slideshow.gif" width="240" alt="Autum Personas — Animated 3D Holographic Bubble Slideshow" />
</p>

<h1 align="center">Autum</h1>

<p align="center">
  <strong>Local, model-agnostic voice-first AI companion for Linux.</strong><br/>
  Multi-persona 3D holographic presence powered by local <a href="https://ollama.com">Ollama</a> models, optional <a href="https://github.com/nyosegawa/speech.cpp"><code>speech.cpp</code></a> Vulkan voice I/O, and PipeWire audio — zero cloud dependencies.
</p>

<p align="center">
  <a href="https://github.com/GeneticxCln/Autum/releases"><img src="https://img.shields.io/github/v/release/GeneticxCln/Autum?color=7cc7e8" alt="Release" /></a>
  <a href="https://github.com/GeneticxCln/Autum/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GeneticxCln/Autum/ci.yml?label=tests" alt="Tests" /></a>
  <img src="https://img.shields.io/badge/platform-Linux%20(Wayland%20%2F%20X11)-7cc7e8" alt="Linux" />
  <img src="https://img.shields.io/badge/privacy-100%25%20local-b4f0dc" alt="100% Local" />
</p>

---

## Personas & 3D Holographic Bubble Designs

Autum includes **5 built-in named personas** — each with their own **bespoke sculpted 3D holographic face**, dual-tone volumetric stardust orb, dynamic wake name, personality prompt, style defaults, and optional paired voice — plus full **Create / Duplicate / Edit / Delete** custom personas (including a face-free **3D Spiral Galaxy** abstract style).

| Persona | Archetype | 3D Bubble Design | Default Voice (`speech.cpp` / Ollama) | Wake Name |
| :--- | :--- | :--- | :--- | :--- |
| **Autum** *(default)* | Grounded Peer | Silver-Ice sculpted male 3D face orb | `ryan` / `male-american-english` | `"Autum"` |
| **Nova** | Playful Spark | Solar peach-coral sculpted 3D face orb | `vivian` / `female-american-english` | `"Nova"` |
| **Vesper** | Dry & Direct | Obsidian-violet sculpted 3D face orb | `sohee` / `female-british-english` | `"Vesper"` |
| **Sage** | Calm Mentor | Emerald-teal mist sculpted 3D face orb | `ono_anna` / `female-british-english` | `"Sage"` |
| **Cleo** | Bold Strategist | Champagne-gold & crimson sculpted 3D face orb | `serena` / `female-american-english` | `"Cleo"` |
| **Custom Personas** | User-defined | Any 3D face orb, face-free frosted orb, or **3D Spiral Galaxy** | Any speaker & delivery style | Custom aliases |

- **Settings → Personality & Style**: Live animated 3D `FaceCloud` preview, one-click in-character voice preview, **Voice Pairing** toggle (auto-switch voice or lock your manual voice), 4 composable conversational style dials (**Response Length**, **Warmth**, **Humor**, **Directness**), custom style notes, and a collapsible **Effective Prompt Preview**.
- **Orb Right-Click Quick Switcher**: Right-click the desktop orb → **Persona** to morph between personas live with zero restart.
- **Shared User Memory & Immutable Safety**: All personas share your persistent `memory.json`, while core epistemic honesty, memory provenance (§5.1), and tool-verification guardrails remain enforced underneath every persona.

---

## Features

- **3 Listening Modes** (switch live via orb right-click menu or Settings):
  - **Push-to-Talk** — hold or tap the orb (or global hotkey with `--hotkey`) to talk; drag the orb anywhere on screen.
  - **Wake Word** — ignores room/TV chatter until you call the active persona's name (e.g. `"Autum"`, `"Hey Nova"`, `"Sage, what time is it?"`), with mid-segment boundary recovery, common-noun & quoted-speech guards, and a 12 s follow-up window.
  - **Hands-Free** — continuous Silero VAD conversation with speaker-echo filtering, `2.16 ms` barge-in cancellation, and optional PipeWire WebRTC AEC (`--aec`) with automatic startup stall rollback so a dead mic can never wedge desktop audio.
- **Durable 3-Tier Memory & Conversational Intelligence**:
  - Native 16k-context Ollama `/api/chat` with adaptive dual-gear reasoning, ask-first rolling structured context compaction (`compact_conversation`, preserving §5.1 observed-data taint), and tool-outcome working memory.
  - 4-stage memory quality filter, canonical slots, structured chronological `HistoryEvent` timelines (`seq`, `kind`, `occurred_at` vs. `recorded_ms`), transactional fresh-snapshot consolidation, per-path `RLock` + `flock` concurrency, automatic `.bak` recovery, and a live **Memory & History** timeline + health banner in Settings.
  - Dynamic ASR vocabulary biasing and opt-in local-first web search grounding (`DuckDuckGo`/`Wikipedia` or self-hosted `SearXNG`).
- **Model-Agnostic Local AI & Modular Voice**:
  - Pick any locally installed Ollama models for **Brain/Chat**, **Vision**, and **Voice (STT/TTS)** with dynamic GPU VRAM swapping — or route Voice I/O to an independently managed [`speech.cpp`](https://github.com/nyosegawa/speech.cpp) Vulkan server (`Qwen3-TTS` + `Qwen3-ASR`, language-locked with prompt-echo filtering).
  - **Early Speculative ASR & Dual-Timeout Endpointing** starts local transcription during trailing pauses (invalidating immediately if you keep speaking), cutting post-pause ASR wait to **`~0.2 ms`**, and fires exact instant commands after a short pause (`instant_silence_ms`, default `260 ms`) while keeping full `silence_ms` for open-ended AI turns.
  - **Spoken Tool Fillers & Pure-NumPy LPC Formant Lip-Sync** speaks brief non-blocking `voice_note` fillers during slow tools (`web_search`, vision, document reads, screen tasks, diagnostics), sanitizes markdown links/emojis/symbols while keeping spoken `°`/`℃`/`℉` units, and drives real-time vowel articulation (`open`/`spread`/`round`) on the 3D holographic `FaceCloud` with zero extra models or VRAM.
  - **1 ms Instant-Command Fast Path, Numbered Badges & Saved Workflows** executes unambiguous local commands (time/date, timers, speaker volume, media playback, window focus, app launch, overlay clear, `scroll` + 15 s `"a little more"` repeat), Set-of-Mark numbered overlay badges (`"show numbers"` / `"click 2"`), and saved parameterized local workflows (`{{field}}` placeholders, `0600` JSON store) without waiting on the LLM while still respecting tool permissions and audit logs.
  - Measured live hardware pipeline (`speech.cpp` Vulkan + Silero VAD + Gemma-4-12B): **`66 ms` ASR**, **`481 ms` LLM first token**, **`1,046 ms` first TTS audio**, **`2.16 ms` barge-in cancel**, **`-8.7 dB` WebRTC AEC echo attenuation**.
- **Local Tools, Desktop Control & Guide Overlay**:
  - Clock, timers, persistent one-shot & recurring **Scheduler** (`0600` atomic store, DST-safe calendar recurrence, live-only §5.1-guarded instructions, and safe title-only startup summaries for missed one-shot reminders), local notes, persistent memory, scoped document/image reading, opt-in live screen watch, Wayland/X11 window management (`KWin`, `Hyprland`, `Sway`, `EWMH`), app launching, and built-in **Self-Diagnosis**.
  - **AT-SPI Background UI Control & Click-Through Guide Overlay**: Inspect and press/type into accessible Linux UI elements in the background via `Gio.DBus` without moving your cursor (redacting emails/URLs/tokens/OTPs before leaving the controller, re-verifying PID & hit coordinates at click time, excluding password fields/secret apps, and escalating risky targets to explicit approval), draw click-through circles/highlights/arrows, numbered badges, and spring-animated target reticles (`LayerOverlay` on Wayland, transparent overlay on X11), plus opt-in **Wayland RemoteDesktop** Drive control (`click`, `double`, `move`, `drag`, `scroll`, `type` with clipboard-safe Unicode/long-text paste fallback, `key_combo`), optional portal session persistence (`persist_mode = 2`), human-input takeover pause, a floating clickable **Approval Pill** with voice quiet-gate, compact floating **Type a Command** bar, global `Ctrl+Shift+Escape`, and `autum --stop` CLI emergency stop.
  - **100% Local Continuous Screen Agent (`run_screen_task`)**: Change-gated `ScreenWatcher` loop that streams single-line commands directly from your local Ollama vision model — or an optional fast **Grounding Model** (e.g. `qwen3-vl:2b-instruct`, ~4× faster pointing, with a one-click **Probe Vision Models** check and **Open at Login** toggle in Settings) — across **4 control modes** (`Background`, `Dry-run`, `Guide`, `Drive`) switchable live from the orb right-click menu or Settings.
- **Privacy by Default**:
  - Localhost-only inference & voice endpoints, fail-closed `allowed_read_dirs`, excluded password/wallet windows, `0600` atomic config/memory/persona storage, privacy-safe structured logs, and explicit approval for destructive actions.

---

## Install

Download the latest release from [**Releases**](https://github.com/GeneticxCln/Autum/releases):

| Package | Command |
| :--- | :--- |
| **AppImage** (any Linux distro) | `chmod +x Autum-*-x86_64.AppImage && ./Autum-*-x86_64.AppImage` |
| **Arch Linux (`.pkg.tar.zst`)** | `sudo pacman -U ./autum-*-any.pkg.tar.zst` |
| **Debian / Ubuntu (`.deb`)** | `sudo apt install ./autum_*_all.deb` |
| **Fedora / openSUSE (`.rpm`)** | `sudo dnf install ./autum-*.noarch.rpm` |
| **From source** | `pip install ".[desktop]" && autum` |

## Prerequisites & Recommended Models

1. **Linux with PipeWire** (`pw-record`, `pw-play`, `wpctl`) and [**Ollama**](https://ollama.com) running locally.
2. Pull any models you prefer (recommended 16 GB GPU setup — 100% GPU with desktop headroom):
   ```bash
   ollama pull lfm3-omni:2b   # Voice STT + TTS (~1.6 GB)
   ollama pull gemma4:12b     # Brain / Chat (~8.0 GB)
   ollama pull qwen3-vl:8b    # Vision (~6.2 GB, swapped on demand)
   ```
3. Launch **Autum** from your app menu or run `autum`. Right-click the orb to switch personas or listening modes, open **Settings → Personality & Style**, or run **Self-Diagnose**.

### Optional: Ultra-Low-Latency Modular Voice Engine (`speech.cpp`)

Autum works out of the box with Ollama alone (`voice_backend = "ollama"`). For sub-100 ms ASR and streaming TTS with natural speaking-style delivery per persona, run [`speech.cpp`](https://github.com/nyosegawa/speech.cpp) independently alongside Ollama:

```bash
# 1. Install speech.cpp independently (Vulkan / Metal / CPU)
curl -fsSL https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.sh | sh

# 2. Pull & serve Qwen3-TTS + Qwen3-ASR on localhost (or install contrib/autum-speech-cpp.service)
speech pull qwen3-tts-1.7b:q6_k qwen3-asr-0.6b
speech serve qwen3-tts-1.7b:q6_k qwen3-asr-0.6b --host 127.0.0.1 --port 8091
```

Then open **Settings → Voice & Audio → Voice Engine → `speech.cpp (Vulkan)`**, verify your speaker/instructions (or let **Personality & Style** pair voices automatically per persona), and click **Save & Apply**.

## Development & Offline Benchmarks

```bash
QT_QPA_PLATFORM=offscreen PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m autum bench --runs 8 --seed 1
PYTHONPATH=src python3 -m autum
```
