"""Local configuration for Autum (WP3 / M5).

Reads an optional TOML file from `$XDG_CONFIG_HOME/autum/config.toml`
(default `~/.config/autum/config.toml`) using Python's standard `tomllib`.
Missing files simply use defaults; invalid values raise ValueError with a
clear message rather than silently misconfiguring the runtime.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
import tomllib
import urllib.parse
from dataclasses import dataclass
from pathlib import Path

from autum.personas import (
    MAX_CUSTOM_INSTRUCTIONS_LEN,
    VALID_DIRECTNESS,
    VALID_HUMOR,
    VALID_VERBOSITY,
    VALID_WARMTH,
)
from autum.runtime import Mode

_VALID_LOG_LEVELS = frozenset({"CRITICAL", "ERROR", "WARNING", "WARN", "INFO", "DEBUG", "NOTSET"})
_VALID_VOICE_BACKENDS = frozenset({"ollama", "speech_cpp"})
_VALID_CONTROL_MODES = frozenset({"dry_run", "background", "drive", "guide"})


def default_config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "autum" / "config.toml"


@dataclass(frozen=True)
class Config:
    mode: Mode = Mode.PUSH_TO_TALK
    aec: bool = False
    silence_ms: int = 700
    instant_silence_ms: int = 260
    barge_in_ms: int = 256
    max_history: int = 20
    max_context_chars: int = 10_000
    ollama_url: str = "http://127.0.0.1:11434"
    model: str = "lfm3-omni:2b"
    chat_model: str = "gemma4:12b"
    vision_model: str = "qwen3-vl:8b"
    grounding_model: str = ""
    dynamic_swap: bool = True
    chat_think: bool = False
    chat_num_ctx: int = 16_384
    auto_memory: bool = True
    web_search: bool = False
    searxng_url: str = ""
    voice: str = "male-american-english"
    voice_backend: str = "ollama"
    persona: str = "autum"
    persona_auto_voice: bool = True
    style_verbosity: str = "balanced"
    style_warmth: str = "balanced"
    style_humor: str = "dry_wit"
    style_directness: str = "balanced"
    style_custom_instructions: str = ""
    speech_url: str = "http://127.0.0.1:8091"
    speech_tts_model: str = "qwen3-tts-1.7b:q6_k"
    speech_asr_model: str = "qwen3-asr-0.6b"
    speech_asr_language: str = "en"
    speech_voice: str = "ryan"
    speech_instructions: str = "Warm, deep, confident"
    speech_denoise: bool = False
    audio_input: str = ""
    audio_output: str = ""
    log_level: str = "INFO"
    data_dir: str = ""
    allowed_read_dirs: tuple[str, ...] = ()
    enabled_integrations: tuple[str, ...] = ("linux_desktop",)
    excluded_windows: tuple[str, ...] = (
        "keepassxc", "1password", "bitwarden", "kwallet", "polkit", "pinentry", "password",
    )
    require_reversible_approval: bool = False
    approval_timeout_s: float = 20.0
    early_asr: bool = True
    instant_commands: bool = True
    desktop_control: bool = True
    remote_desktop_control: bool = False
    persist_portal_session: bool = False
    human_takeover_pause: bool = True
    control_mode: str = "background"

    def __post_init__(self) -> None:
        if not isinstance(self.mode, Mode):
            if not isinstance(self.mode, str):
                raise ValueError(f"mode must be a string, got {type(self.mode).__name__}")
            object.__setattr__(self, "mode", Mode(self.mode))
        for bool_field in (
            "aec",
            "dynamic_swap",
            "chat_think",
            "auto_memory",
            "web_search",
            "persona_auto_voice",
            "speech_denoise",
            "require_reversible_approval",
            "early_asr",
            "instant_commands",
            "desktop_control",
            "remote_desktop_control",
            "persist_portal_session",
            "human_takeover_pause",
        ):
            if not isinstance(getattr(self, bool_field), bool):
                raise ValueError(f"{bool_field} must be a boolean")
        for str_field in (
            "ollama_url",
            "model",
            "chat_model",
            "vision_model",
            "grounding_model",
            "searxng_url",
            "voice",
            "voice_backend",
            "persona",
            "style_verbosity",
            "style_warmth",
            "style_humor",
            "style_directness",
            "style_custom_instructions",
            "speech_url",
            "speech_tts_model",
            "speech_asr_model",
            "speech_asr_language",
            "control_mode",
            "speech_voice",
            "speech_instructions",
            "audio_input",
            "audio_output",
            "log_level",
            "data_dir",
        ):
            if not isinstance(getattr(self, str_field), str):
                raise ValueError(f"{str_field} must be a string")
        norm_persona = self.persona.strip().lower() or "autum"
        object.__setattr__(self, "persona", norm_persona)
        for style_field, valid_vals in (
            ("style_verbosity", VALID_VERBOSITY),
            ("style_warmth", VALID_WARMTH),
            ("style_humor", VALID_HUMOR),
            ("style_directness", VALID_DIRECTNESS),
        ):
            norm_style = getattr(self, style_field).strip().lower()
            if norm_style not in valid_vals:
                raise ValueError(f"{style_field} must be one of {list(valid_vals)}")
            object.__setattr__(self, style_field, norm_style)
        if len(self.style_custom_instructions) > MAX_CUSTOM_INSTRUCTIONS_LEN:
            raise ValueError(f"style_custom_instructions must be at most {MAX_CUSTOM_INSTRUCTIONS_LEN} characters")
        norm_backend = self.voice_backend.strip().lower()
        if norm_backend not in _VALID_VOICE_BACKENDS:
            raise ValueError(f"voice_backend must be one of {sorted(_VALID_VOICE_BACKENDS)}")
        object.__setattr__(self, "voice_backend", norm_backend)
        norm_cmode = self.control_mode.strip().lower()
        if norm_cmode not in _VALID_CONTROL_MODES:
            raise ValueError(f"control_mode must be one of {sorted(_VALID_CONTROL_MODES)}")
        object.__setattr__(self, "control_mode", norm_cmode)
        if not self.model.strip():
            raise ValueError("model must be non-empty")
        for req_speech in ("speech_tts_model", "speech_asr_model", "speech_voice"):
            if not getattr(self, req_speech).strip():
                raise ValueError(f"{req_speech} must be non-empty")
        if len(self.speech_instructions) > 240:
            raise ValueError("speech_instructions must be at most 240 characters")
        if self.log_level.upper() not in _VALID_LOG_LEVELS:
            raise ValueError(f"log_level must be one of {sorted(_VALID_LOG_LEVELS)}")
        for tuple_field in ("allowed_read_dirs", "enabled_integrations", "excluded_windows"):
            val = getattr(self, tuple_field)
            if isinstance(val, (str, bytes)) or not isinstance(val, (list, tuple)):
                raise ValueError(f"{tuple_field} must be a list of strings")
            if not all(isinstance(item, str) for item in val):
                raise ValueError(f"{tuple_field} entries must all be strings")
            if isinstance(val, list):
                object.__setattr__(self, tuple_field, tuple(val))
        for int_field, lo, hi in (
            ("silence_ms", 100, 5000),
            ("instant_silence_ms", 80, 2000),
            ("barge_in_ms", 64, 2000),
            ("max_history", 2, 200),
            ("max_context_chars", 500, 200_000),
            ("chat_num_ctx", 2048, 131_072),
        ):
            val = getattr(self, int_field)
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{int_field} must be an integer")
            if val < lo or val > hi:
                raise ValueError(f"{int_field} must be between {lo} and {hi}")
        if (
            isinstance(self.approval_timeout_s, bool)
            or not isinstance(self.approval_timeout_s, (int, float))
            or not math.isfinite(self.approval_timeout_s)
        ):
            raise ValueError("approval_timeout_s must be a finite number")
        if self.approval_timeout_s < 2.0 or self.approval_timeout_s > 120.0:
            raise ValueError("approval_timeout_s must be between 2 and 120")
        if self.searxng_url.strip():
            try:
                sx = urllib.parse.urlparse(self.searxng_url.strip())
                sx_port = sx.port
            except ValueError as exc:
                raise ValueError(f"invalid searxng_url: {exc}") from None
            if sx.scheme not in ("http", "https") or not sx.hostname:
                raise ValueError("searxng_url must be an http:// or https:// URL when set")
            if sx_port is not None and not (1 <= sx_port <= 65535):
                raise ValueError("searxng_url port must be between 1 and 65535")
        for url_field in ("ollama_url", "speech_url"):
            raw_url = getattr(self, url_field)
            try:
                parsed = urllib.parse.urlparse(raw_url)
                port = parsed.port
            except ValueError as exc:
                raise ValueError(f"invalid {url_field}: {exc}") from None
            if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                raise ValueError(f"{url_field} must point to localhost (plan §5.5)")
            if port is not None and not (1 <= port <= 65535):
                raise ValueError(f"{url_field} port must be between 1 and 65535")

    def resolved_data_dir(self) -> Path | None:
        return Path(self.data_dir).expanduser() if self.data_dir else None

    def resolved_chat_model(self) -> str:
        return (self.chat_model or self.model).strip()

    def resolved_vision_model(self) -> str:
        return (self.vision_model or self.chat_model or self.model).strip()

    def resolved_grounding_model(self) -> str:
        return (self.grounding_model or "").strip() or self.resolved_vision_model()

    def resolved_allowed_read_dirs(self) -> tuple[Path, ...]:
        return tuple(Path(p).expanduser() for p in self.allowed_read_dirs if p)

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode.value,
            "aec": self.aec,
            "silence_ms": self.silence_ms,
            "instant_silence_ms": self.instant_silence_ms,
            "barge_in_ms": self.barge_in_ms,
            "max_history": self.max_history,
            "max_context_chars": self.max_context_chars,
            "ollama_url": self.ollama_url,
            "model": self.model,
            "chat_model": self.chat_model,
            "vision_model": self.vision_model,
            "grounding_model": self.grounding_model,
            "dynamic_swap": self.dynamic_swap,
            "chat_think": self.chat_think,
            "chat_num_ctx": self.chat_num_ctx,
            "auto_memory": self.auto_memory,
            "web_search": self.web_search,
            "searxng_url": self.searxng_url,
            "voice": self.voice,
            "voice_backend": self.voice_backend,
            "persona": self.persona,
            "persona_auto_voice": self.persona_auto_voice,
            "style_verbosity": self.style_verbosity,
            "style_warmth": self.style_warmth,
            "style_humor": self.style_humor,
            "style_directness": self.style_directness,
            "style_custom_instructions": self.style_custom_instructions,
            "speech_url": self.speech_url,
            "speech_tts_model": self.speech_tts_model,
            "speech_asr_model": self.speech_asr_model,
            "speech_asr_language": self.speech_asr_language,
            "speech_voice": self.speech_voice,
            "speech_instructions": self.speech_instructions,
            "speech_denoise": self.speech_denoise,
            "audio_input": self.audio_input,
            "audio_output": self.audio_output,
            "log_level": self.log_level,
            "data_dir": self.data_dir,
            "allowed_read_dirs": list(self.allowed_read_dirs),
            "enabled_integrations": list(self.enabled_integrations),
            "excluded_windows": list(self.excluded_windows),
            "require_reversible_approval": self.require_reversible_approval,
            "approval_timeout_s": self.approval_timeout_s,
            "early_asr": self.early_asr,
            "instant_commands": self.instant_commands,
            "desktop_control": self.desktop_control,
            "remote_desktop_control": self.remote_desktop_control,
            "persist_portal_session": self.persist_portal_session,
            "human_takeover_pause": self.human_takeover_pause,
            "control_mode": self.control_mode,
        }

    def to_toml(self) -> str:
        """Serialize this validated Config to clean TOML."""
        def _fmt_str(s: str) -> str:
            # TOML 1.0 forbids unescaped DEL (U+007F) in basic strings, which json.dumps emits raw.
            return json.dumps(s, ensure_ascii=False).replace("\x7f", "\\u007f")

        def _fmt(val: object) -> str:
            if isinstance(val, bool):
                return "true" if val else "false"
            if isinstance(val, (int, float)):
                return str(val)
            if isinstance(val, str):
                return _fmt_str(val)
            if isinstance(val, (list, tuple)):
                return "[" + ", ".join(_fmt_str(str(x)) for x in val) + "]"
            raise TypeError(f"unsupported TOML value: {val!r}")

        lines = ["# Autum local configuration (managed by Autum Settings)"]
        for key, val in self.to_dict().items():
            lines.append(f"{key} = {_fmt(val)}")
        return "\n".join(lines) + "\n"

    def save(self, path: Path | None = None) -> Path:
        """Atomically write validated config to disk with owner-only permissions (0700 / 0600)."""
        cfg_path = path or default_config_path()
        parent_existed = cfg_path.parent.exists()
        cfg_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not parent_existed or cfg_path.parent.name == "autum":
            try:
                os.chmod(cfg_path.parent, 0o700)
            except OSError:
                pass
        if cfg_path.is_file():
            try:
                self.load(cfg_path)
            except Exception:
                backup = cfg_path.with_name(f"{cfg_path.name}.corrupt.{time.time_ns() // 1_000_000}")
                try:
                    cfg_path.replace(backup)
                    os.chmod(backup, 0o600)
                except OSError:
                    pass
        fd, tmp_name = tempfile.mkstemp(prefix=f".{cfg_path.name}.", suffix=".tmp", dir=str(cfg_path.parent))
        tmp = Path(tmp_name)
        try:
            os.fchmod(fd, 0o600)
            fh = os.fdopen(fd, "w", encoding="utf-8")
        except Exception:
            os.close(fd)
            tmp.unlink(missing_ok=True)
            raise
        try:
            with fh:
                fh.write(self.to_toml())
            tmp.replace(cfg_path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
        return cfg_path

    @classmethod
    def load(cls, path: Path | None = None) -> Config:
        cfg_path = path or default_config_path()
        if not cfg_path.is_file():
            return cls()
        raw = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: expected a TOML table")
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"{cfg_path}: unknown config keys {sorted(unknown)}")
        return cls(**raw)
