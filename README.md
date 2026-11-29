<p align="center">
  <img src="assets/autum-orb.png" width="180" alt="Autum 3D Stardust Orb" />
</p>

<h1 align="center">Autum</h1>

<p align="center">
  <strong>Local, model-agnostic voice-first AI assistant for Linux.</strong><br/>
  A floating 3D stardust orb powered by local <a href="https://ollama.com">Ollama</a> models and PipeWire audio — zero cloud dependencies.
</p>

<p align="center">
  <a href="https://github.com/GeneticxCln/Autum/releases"><img src="https://img.shields.io/github/v/release/GeneticxCln/Autum?color=7cc7e8" alt="Release" /></a>
  <a href="https://github.com/GeneticxCln/Autum/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/GeneticxCln/Autum/ci.yml?label=tests" alt="Tests" /></a>
  <img src="https://img.shields.io/badge/platform-Linux%20(Wayland%20%2F%20X11)-blue" alt="Linux" />
</p>

---

## Features

- **3 Listening Modes** (switch live via right-click orb menu or Settings):
  - **Push-to-Talk** — hold the orb to talk, drag anywhere on screen.
  - **Wake Word (`"Autum"`)** — ignores room/TV chatter until you call `"Autum"` / `"Hey Autum"`, with a 12 s follow-up window.
  - **Hands-Free** — continuous Silero VAD conversation with speaker echo filtering and barge-in.
- **Agentic Intelligence & Memory** — native 16k-context Ollama `/api/chat` with adaptive dual-gear reasoning, 3-tier persistent memory with phonetic/trigram recall & background fact consolidation, cross-restart episodic continuity, tool-outcome working memory, dynamic ASR vocabulary biasing, and opt-in privacy-first web search grounding (`DuckDuckGo`/`Wikipedia` or `SearXNG`).
- **Model-Agnostic Local AI & Modular Voice** — pick any locally installed Ollama models for **Brain/Chat**, **Vision**, and **Voice (STT/TTS)** in the sidebar-tabbed Settings UI with dynamic GPU VRAM swapping, or optionally route Voice I/O to an independently managed [`speech.cpp`](https://github.com/nyosegawa/speech.cpp) Vulkan server (`Qwen3-TTS` + `Qwen3-ASR`).
- **Local Tools & Desktop Control** — clock, timers, local notes, persistent memory, scoped document/image reading, live opt-in screen watch, Wayland/X11 window management (`KWin`, `Hyprland`, `Sway`, `EWMH`), app launching, and built-in self-diagnosis.
- **Privacy by Default** — localhost-only Ollama, fail-closed `allowed_read_dirs`, excluded password/wallet windows, secret redaction in logs, and explicit approval for destructive actions.

## Install

Download the latest release from [**Releases**](https://github.com/GeneticxCln/Autum/releases):

| Package | Command |
| :--- | :--- |
| **AppImage** (any Linux distro) | `chmod +x Autum-*-x86_64.AppImage && ./Autum-*-x86_64.AppImage` |
| **Debian / Ubuntu (`.deb`)** | `sudo apt install ./autum_*_all.deb` |
| **Fedora / openSUSE (`.rpm`)** | `sudo dnf install ./autum-*.noarch.rpm` |
| **From source** | `pip install ".[desktop]" && autum` |

## Prerequisites & Recommended Models

1. **Linux with PipeWire** (`pw-record`, `pw-play`, `wpctl`) and [**Ollama**](https://ollama.com) running locally.
2. Pull any models you prefer (recommended 16 GB GPU setup — 100% GPU with ~3 GB desktop headroom):
   ```bash
   ollama pull lfm3-omni:2b   # Voice STT + TTS (~1.6 GB)
   ollama pull gemma4:12b     # Brain / Chat (~8.0 GB)
   ollama pull qwen3-vl:8b    # Vision (~6.2 GB, swapped on demand)
   ```
3. Launch **Autum** from your app menu or run `autum`. Right-click the orb to switch listening mode, open **Settings** (shows version & live model pickers), or run **Self-Diagnose**.

### Optional: Ultra-Low-Latency Modular Voice Engine (`speech.cpp`)

Autum works out of the box with Ollama alone (`voice_backend = "ollama"`). For ~100 ms streaming TTS with natural speaking-style control and vocabulary-biased ASR, you can optionally run [`speech.cpp`](https://github.com/nyosegawa/speech.cpp) independently alongside Ollama:

```bash
# 1. Install speech.cpp independently (Vulkan / Metal / CPU)
curl -fsSL https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.sh | sh

# 2. Pull & serve Qwen3-TTS + Qwen3-ASR on localhost (or install contrib/autum-speech-cpp.service)
speech pull qwen3-tts-1.7b:q6_k qwen3-asr-0.6b
speech serve qwen3-tts-1.7b:q6_k qwen3-asr-0.6b --host 127.0.0.1 --port 8091
```

Then open **Settings → Listening & Voice → Voice Engine → `speech.cpp (Vulkan)`**, pick a speaker (e.g. `ryan`) and speaking style (`Warm, deep, confident`), and click **Save & Apply**.

## Development

```bash
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m autum
```
