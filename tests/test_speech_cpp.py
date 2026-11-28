"""Tests for the modular optional `speech.cpp` voice backend (`src/autum/speech_cpp.py`)."""

from __future__ import annotations

import array
import asyncio
import json

import httpx

from autum.speech_cpp import (
    RoutedSpeech,
    RoutedTranscriber,
    SpeechCppSpeech,
    SpeechCppTranscriber,
    check_speech_cpp_ready,
    speech_serve_hint,
)


def run(coro):
    return asyncio.run(coro)


def test_speech_cpp_tts_streams_aligned_pcm_handles_48k_and_falls_back_on_unsupported_instructions():
    seen_bodies: list[dict] = []

    # 8 samples of 48 kHz mono s16le -> should decimate 2:1 into 4 samples of 24 kHz even across odd byte chunks
    raw_48k = array.array("h", [100, 200, 300, 400, 500, 600, 700, 800]).tobytes()

    class OddChunkStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield raw_48k[:5]   # odd byte boundary (2.5 samples)
            yield raw_48k[5:11] # odd byte boundary
            yield raw_48k[11:]  # remainder

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen_bodies.append(body)
        if "instructions" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "instructions not supported", "type": "invalid_request_error", "param": "instructions"}},
            )
        return httpx.Response(200, headers={"X-Sample-Rate": "48000"}, stream=OddChunkStream())

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            tts = SpeechCppSpeech(
                client,
                base_url="http://127.0.0.1:8091",
                tts_model="irodori-tts-mf",
                voice="ryan",
                instructions="Warm, deep, confident",
            )
            routed = RoutedSpeech(tts)
            out = bytearray()
            async for chunk in routed.stream("Hello world."):
                assert len(chunk) % 2 == 0
                out.extend(chunk)
            return bytes(out)

    pcm_24k = run(go())
    # First request tried instructions; second retried cleanly without instructions and omitted `model`
    assert len(seen_bodies) == 2
    assert "model" not in seen_bodies[0] and seen_bodies[0]["instructions"] == "Warm, deep, confident"
    assert "instructions" not in seen_bodies[1]
    samples = array.array("h")
    samples.frombytes(pcm_24k)
    assert list(samples) == [100, 300, 500, 700]


def test_speech_cpp_transcriber_sends_prompt_and_falls_back_when_model_rejects_prompt_or_denoise():
    calls: list[bytes] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(req.content)
        raw = req.content.decode("utf-8", errors="replace")
        if 'name="noise_reduction"' in raw:
            return httpx.Response(400, json={"error": {"param": "noise_reduction", "code": "unsupported_parameter"}})
        if 'name="prompt"' in raw:
            return httpx.Response(400, json={"error": {"param": "prompt", "code": "unsupported_parameter"}})
        return httpx.Response(200, json={"text": "  Hey Autum what time is it?  "})

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            asr = SpeechCppTranscriber(client, asr_model="parakeet-tdt-0.6b-v3", denoise=True)
            routed = RoutedTranscriber(asr)
            return await routed.transcribe(b"RIFF....WAVEfmt ")

    text = run(go())
    assert text == "Hey Autum what time is it?"
    assert len(calls) == 3  # stripped noise_reduction, then prompt, then succeeded


def test_check_speech_cpp_ready_verifies_synthesis_and_recognition_tasks():
    def ok_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "Qwen3-TTS-12Hz-1.7B-CustomVoice", "speech": {"task": "synthesis"}},
                    {"id": "Qwen3-ASR-0.6B", "speech": {"task": "recognition"}},
                ]
            },
        )

    def missing_asr_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(
            200,
            json={"data": [{"id": "Qwen3-TTS-12Hz-1.7B-CustomVoice", "speech": {"task": "synthesis"}}]},
        )

    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(ok_handler)) as c_ok:
            assert await check_speech_cpp_ready(c_ok) is None
        async with httpx.AsyncClient(transport=httpx.MockTransport(missing_asr_handler)) as c_bad:
            err = await check_speech_cpp_ready(c_bad)
            assert err is not None and "recognition" in err
            assert speech_serve_hint() in err

    run(go())


def test_settings_bridge_and_diagnostics_support_speech_cpp_modular_backend(tmp_path, monkeypatch):
    from autum.config import Config
    from autum.diagnostics import _suggest_fix, run_system_health_checks
    from autum.presence.settings_bridge import SettingsBridge

    cfg_path = tmp_path / "config.toml"
    bridge = SettingsBridge(config_path=cfg_path)

    payload = bridge.defaultSettings()
    payload.update(
        {
            "voice_backend": "speech_cpp",
            "speech_url": "http://127.0.0.1:8091",
            "speech_tts_model": "qwen3-tts-1.7b:q6_k",
            "speech_asr_model": "qwen3-asr-0.6b",
            "speech_voice": "ryan",
            "speech_instructions": "Warm, deep, confident",
            "speech_denoise": True,
            "model": "unpulled-ollama-voice:2b",
            "chat_model": "gemma4:12b",
            "vision_model": "qwen3-vl:8b",
        }
    )
    saved = bridge.saveAndApply(payload)
    assert saved["ok"] is True

    # Mode persistence preserves all modular speech_cpp fields via dataclasses.replace
    bridge.setModeAndPersist("wake_word")
    reloaded = Config.load(cfg_path)
    assert reloaded.mode.value == "wake_word"
    assert reloaded.voice_backend == "speech_cpp"
    assert reloaded.speech_voice == "ryan"
    assert reloaded.speech_tts_model == "qwen3-tts-1.7b:q6_k"
    assert reloaded.speech_asr_model == "qwen3-asr-0.6b"
    assert reloaded.speech_instructions == "Warm, deep, confident"
    assert reloaded.speech_denoise is True

    # When voice_backend == "speech_cpp", setupStatus does NOT require Ollama's voice `model`
    monkeypatch.setattr(
        "autum.presence.settings_bridge.query_ollama_models",
        lambda *_a, **_k: [
            {"name": "gemma4:12b", "size_gb": 8.0, "loaded": True, "status": "100% GPU"},
            {"name": "qwen3-vl:8b", "size_gb": 8.5, "loaded": False, "status": "on disk"},
        ],
    )
    st = bridge.setupStatus()
    assert st["missing_models"] == []

    # Diagnostics reports `voice_engine` check (error when offline, ok when loaded)
    monkeypatch.setattr(
        "autum.diagnostics.query_ollama_models",
        lambda *_a, **_k: [
            {"name": "gemma4:12b", "size_gb": 8.0, "loaded": True, "status": "100% GPU"},
            {"name": "qwen3-vl:8b", "size_gb": 8.5, "loaded": False, "status": "on disk"},
        ],
    )
    monkeypatch.setattr(
        "autum.speech_cpp.query_speech_cpp_status",
        lambda *_a, **_k: {"reachable": False, "binary": "", "models": [], "tasks": [], "error": "Connection refused"},
    )
    rep_down = run_system_health_checks(reloaded)
    ve_down = next(c for c in rep_down["checks"] if c["section"] == "voice_engine")
    assert ve_down["status"] == "error"
    assert "speech serve qwen3-tts-1.7b:q6_k qwen3-asr-0.6b re-use" in ve_down["suggestion"]

    monkeypatch.setattr(
        "autum.speech_cpp.query_speech_cpp_status",
        lambda *_a, **_k: {
            "reachable": True,
            "binary": "/home/user/.local/bin/speech",
            "models": ["Qwen3-TTS-12Hz-1.7B-CustomVoice", "Qwen3-ASR-0.6B"],
            "tasks": ["recognition", "synthesis"],
            "error": "",
        },
    )
    rep_up = run_system_health_checks(reloaded)
    ve_up = next(c for c in rep_up["checks"] if c["section"] == "voice_engine")
    assert ve_up["status"] == "ok"
    assert "ryan" in ve_up["summary"]
    assert "speech serve" in _suggest_fix("speech_cpp", "server not reachable")

