"""Optional modular voice adapter for an independently managed `speech.cpp` server.

`speech.cpp` (`speech serve`) is NEVER a dependency of Autum: users run and
manage it independently on localhost (e.g. `http://127.0.0.1:8091`) while Autum
communicates strictly through OpenAI-compatible `/v1/audio/speech` and
`/v1/audio/transcriptions` endpoints.
"""

from __future__ import annotations

import array
from pathlib import Path
import shutil
from typing import Any, AsyncIterator, Callable
import urllib.error
import urllib.request
import json

import httpx

DEFAULT_SPEECH_URL = "http://127.0.0.1:8091"
TARGET_SPEECH_RATE = 24_000
DEFAULT_ASR_PROMPT = "Autum, PipeWire, KWin, Hyprland, Sway, Wayland, Ollama"

QWEN3_TTS_SPEAKERS: tuple[str, ...] = (
    "ryan",
    "aiden",
    "dylan",
    "eric",
    "serena",
    "vivian",
    "ono_anna",
    "sohee",
    "uncle_fu",
)


def find_speech_binary() -> str | None:
    """Locate an independently installed `speech` binary if present on PATH or `~/.local/bin`."""
    hit = shutil.which("speech")
    if hit:
        return hit
    local_bin = Path.home() / ".local" / "bin" / "speech"
    if local_bin.is_file():
        return str(local_bin)
    return None


def speech_serve_hint(
    tts_model: str = "qwen3-tts-1.7b:q6_k",
    asr_model: str = "qwen3-asr-0.6b",
    speech_url: str = DEFAULT_SPEECH_URL,
    *,
    denoise: bool = False,
) -> str:
    """Build a copyable CLI command showing how to start `speech serve` on localhost."""
    import urllib.parse

    parsed = urllib.parse.urlparse(speech_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8091
    extra = " re-use" if denoise else ""
    return f"speech serve {tts_model} {asr_model}{extra} --host {host} --port {port}"


def resample_pcm_s16le(pcm: bytes, src_rate: int, dst_rate: int = TARGET_SPEECH_RATE) -> bytes:
    """Convert 16-bit little-endian mono PCM from `src_rate` to `dst_rate`."""
    even_len = len(pcm) - (len(pcm) % 2)
    if even_len <= 0:
        return b""
    pcm = pcm[:even_len]
    if src_rate <= 0 or src_rate == dst_rate:
        return pcm
    src = array.array("h")
    src.frombytes(pcm)
    n_src = len(src)
    if n_src == 0:
        return b""
    if src_rate == dst_rate * 2:
        return array.array("h", src[::2]).tobytes()
    n_dst = max(1, int(round(n_src * dst_rate / src_rate)))
    if n_src == 1:
        return array.array("h", [src[0]] * n_dst).tobytes()
    out = array.array("h", [0]) * n_dst
    scale = (n_src - 1) / max(1, n_dst - 1)
    for i in range(n_dst):
        pos = i * scale
        lo = int(pos)
        hi = min(lo + 1, n_src - 1)
        frac = pos - lo
        val = src[lo] * (1.0 - frac) + src[hi] * frac
        out[i] = max(-32768, min(32767, int(round(val))))
    return out.tobytes()


def _error_param(raw: bytes | str) -> str:
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    try:
        obj = json.loads(text)
    except ValueError:
        return ""
    err = obj.get("error") if isinstance(obj, dict) else None
    if isinstance(err, dict):
        return str(err.get("param") or "")
    return ""


class SpeechCppSpeech:
    """Streams 24 kHz 16-bit mono PCM from an independent `speech.cpp` HTTP server."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str = DEFAULT_SPEECH_URL,
        tts_model: str = "qwen3-tts-1.7b:q6_k",
        voice: str = "ryan",
        instructions: str = "Warm, deep, confident",
    ) -> None:
        self.client = client
        self.base_url = base_url.rstrip("/")
        self._tts_model = tts_model
        self.voice = voice
        self.instructions = instructions
        self._supports_instructions = "0.6b" not in tts_model.lower()

    @property
    def model(self) -> str:
        return self._tts_model

    @model.setter
    def model(self, value: str) -> None:
        self._tts_model = value
        self._supports_instructions = "0.6b" not in value.lower()

    def _build_body(self, text: str, *, include_instructions: bool) -> dict[str, Any]:
        # Omit `model` so speech.cpp uses its active synthesis model regardless of
        # whether it was launched via catalog alias (`qwen3-tts-1.7b:q6_k`) or GGUF path.
        body: dict[str, Any] = {
            "input": text,
            "voice": self.voice,
            "response_format": "pcm",
        }
        clean_inst = (self.instructions or "").strip()
        if include_instructions and clean_inst:
            body["instructions"] = clean_inst
        return body

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        want_inst = self._supports_instructions and bool((self.instructions or "").strip())
        body = self._build_body(text, include_instructions=want_inst)
        retry_without_inst = False

        async with self.client.stream("POST", f"{self.base_url}/v1/audio/speech", json=body) as r:
            if r.status_code != 200:
                err_bytes = await r.aread()
                if r.status_code == 400 and want_inst and _error_param(err_bytes) == "instructions":
                    self._supports_instructions = False
                    retry_without_inst = True
                else:
                    raise RuntimeError(f"speech.cpp TTS failed ({r.status_code}): {err_bytes[:200]!r}")
            else:
                async for pcm in self._iter_aligned_pcm(r):
                    yield pcm
                return

        if retry_without_inst:
            fallback = self._build_body(text, include_instructions=False)
            async with self.client.stream("POST", f"{self.base_url}/v1/audio/speech", json=fallback) as r2:
                if r2.status_code != 200:
                    raise RuntimeError(f"speech.cpp TTS failed ({r2.status_code}): {(await r2.aread())[:200]!r}")
                async for pcm in self._iter_aligned_pcm(r2):
                    yield pcm

    @staticmethod
    async def _iter_aligned_pcm(resp: httpx.Response) -> AsyncIterator[bytes]:
        try:
            src_rate = int(resp.headers.get("X-Sample-Rate") or TARGET_SPEECH_RATE)
        except ValueError:
            src_rate = TARGET_SPEECH_RATE
        carry = b""
        decim_skip = False
        async for chunk in resp.aiter_bytes():
            if not chunk:
                continue
            buf = carry + chunk
            if len(buf) % 2 == 1:
                carry = buf[-1:]
                buf = buf[:-1]
            else:
                carry = b""
            if not buf:
                continue
            if src_rate == TARGET_SPEECH_RATE * 2:
                samples = array.array("h")
                samples.frombytes(buf)
                start = 1 if decim_skip else 0
                decim_skip = ((len(samples) - start) % 2) == 1
                sliced = samples[start::2]
                if sliced:
                    yield sliced.tobytes()
            elif src_rate != TARGET_SPEECH_RATE:
                out = resample_pcm_s16le(buf, src_rate, TARGET_SPEECH_RATE)
                if out:
                    yield out
            else:
                yield buf


class SpeechCppTranscriber:
    """Transcribes 16-bit WAV audio via an independent `speech.cpp` HTTP server."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        base_url: str = DEFAULT_SPEECH_URL,
        asr_model: str = "qwen3-asr-0.6b",
        prompt: str = DEFAULT_ASR_PROMPT,
        prompt_provider: Callable[[], str] | None = None,
        language: str = "en",
        denoise: bool = False,
    ) -> None:
        self.client = client
        self.base_url = base_url.rstrip("/")
        self._asr_model = asr_model
        self.prompt = prompt
        self.prompt_provider = prompt_provider
        self.language = (language or "").strip()
        self.denoise = denoise
        self._supports_prompt = True
        self._supports_language = True
        self._supports_denoise = True

    @property
    def model(self) -> str:
        return self._asr_model

    @model.setter
    def model(self, value: str) -> None:
        self._asr_model = value
        self._supports_prompt = True
        self._supports_language = True

    @staticmethod
    def _is_prompt_echo(text: str, prompt: str) -> bool:
        """Detect silence/noise hallucinations where Qwen3-ASR echoes back the vocabulary prompt."""
        clean_t = "".join(ch for ch in text.lower() if ch.isalnum() or ch.isspace()).strip()
        clean_p = "".join(ch for ch in prompt.lower() if ch.isalnum() or ch.isspace()).strip()
        if not clean_t or not clean_p:
            return False
        return clean_t == clean_p

    async def transcribe(self, wav: bytes) -> str:
        active_prompt = self.prompt
        if self.prompt_provider is not None:
            try:
                provided = self.prompt_provider()
                if provided:
                    active_prompt = provided
            except Exception:
                pass
        lang = self.language.strip().lower()
        send_lang = bool(lang and lang != "auto")
        for _attempt in range(4):
            data: dict[str, str] = {}
            if self._supports_prompt and active_prompt:
                data["prompt"] = active_prompt[:300]
            if send_lang and self._supports_language:
                data["language"] = lang
            if self.denoise and self._supports_denoise:
                data["noise_reduction"] = "near_field"
            r = await self.client.post(
                f"{self.base_url}/v1/audio/transcriptions",
                data=data,
                files={"file": ("speech.wav", wav, "audio/wav")},
            )
            if r.status_code == 200:
                text = str((r.json() or {}).get("text") or "").strip()
                if active_prompt and self._is_prompt_echo(text, active_prompt):
                    return ""
                return text
            if r.status_code == 400:
                bad_param = _error_param(r.content)
                if bad_param == "prompt" and self._supports_prompt:
                    self._supports_prompt = False
                    continue
                if bad_param == "language" and self._supports_language:
                    self._supports_language = False
                    continue
                if bad_param == "noise_reduction" and self._supports_denoise:
                    self._supports_denoise = False
                    continue
            raise RuntimeError(f"speech.cpp transcription failed ({r.status_code}): {r.text[:200]}")
        return ""


class RoutedSpeech:
    """Hot-swappable `Synthesizer` wrapper delegating to either Ollama or `speech.cpp`."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def model(self) -> str:
        return str(getattr(self.inner, "model", ""))

    def stream(self, text: str) -> AsyncIterator[bytes]:
        return self.inner.stream(text)


class RoutedTranscriber:
    """Hot-swappable `Transcriber` wrapper delegating to either Ollama or `speech.cpp`."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    @property
    def model(self) -> str:
        return str(getattr(self.inner, "model", ""))

    async def transcribe(self, wav: bytes) -> str:
        return await self.inner.transcribe(wav)


def _extract_tasks(models_payload: Any) -> tuple[list[str], set[str]]:
    names: list[str] = []
    tasks: set[str] = set()
    data = models_payload.get("data") if isinstance(models_payload, dict) else None
    for item in data or ():
        if not isinstance(item, dict):
            continue
        mid = str(item.get("id") or "").strip()
        if mid:
            names.append(mid)
        speech_meta = item.get("speech")
        if isinstance(speech_meta, dict):
            task = str(speech_meta.get("task") or "").strip().lower()
            if task:
                tasks.add(task)
    return names, tasks


async def check_speech_cpp_ready(
    client: httpx.AsyncClient,
    *,
    base_url: str = DEFAULT_SPEECH_URL,
    tts_model: str = "qwen3-tts-1.7b:q6_k",
    asr_model: str = "qwen3-asr-0.6b",
    denoise: bool = False,
) -> str | None:
    """Return `None` if `speech serve` is healthy with TTS + ASR loaded, else a clear fix message."""
    base = base_url.rstrip("/")
    hint = speech_serve_hint(tts_model, asr_model, base_url, denoise=denoise)
    try:
        hr = await client.get(f"{base}/health", timeout=2.5)
        mr = await client.get(f"{base}/v1/models", timeout=2.5)
    except httpx.HTTPError:
        return f"speech.cpp server is not reachable at {base}. Start it independently with: `{hint}`"
    if hr.status_code != 200 or mr.status_code != 200:
        return f"speech.cpp at {base} returned HTTP {hr.status_code}/{mr.status_code}. Check `{hint}`."
    try:
        models_json = mr.json()
    except ValueError:
        return f"speech.cpp at {base} returned non-JSON `/v1/models` response."
    names, tasks = _extract_tasks(models_json)
    if not names:
        return f"speech.cpp at {base} has no models loaded. Start it with: `{hint}`"
    if tasks:
        missing_tasks = [t for t in ("synthesis", "recognition") if t not in tasks]
        if missing_tasks:
            return f"speech.cpp at {base} is missing {', '.join(missing_tasks)} model(s). Start it with: `{hint}`"
    return None


def query_speech_cpp_status(base_url: str = DEFAULT_SPEECH_URL, timeout_s: float = 2.0) -> dict[str, Any]:
    """Synchronous status snapshot for Self-Diagnosis and Settings UI (localhost-only)."""
    import urllib.parse

    clean = (base_url or DEFAULT_SPEECH_URL).strip().rstrip("/")
    parsed = urllib.parse.urlparse(clean)
    binary = find_speech_binary()
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
        return {
            "reachable": False,
            "binary": binary or "",
            "models": [],
            "tasks": [],
            "error": "speech_url must point to localhost",
        }
    try:
        with urllib.request.urlopen(f"{clean}/health", timeout=timeout_s) as hr:
            if hr.status != 200:
                return {"reachable": False, "binary": binary or "", "models": [], "tasks": [], "error": f"HTTP {hr.status}"}
        with urllib.request.urlopen(f"{clean}/v1/models", timeout=timeout_s) as mr:
            payload = json.loads(mr.read().decode("utf-8", errors="replace"))
    except (OSError, urllib.error.URLError, ValueError) as exc:
        return {
            "reachable": False,
            "binary": binary or "",
            "models": [],
            "tasks": [],
            "error": str(exc),
        }
    names, tasks = _extract_tasks(payload)
    return {
        "reachable": True,
        "binary": binary or "",
        "models": names,
        "tasks": sorted(tasks),
        "error": "",
    }
