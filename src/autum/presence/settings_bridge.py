"""Settings bridge between Autum's QML Settings app, local config.toml, and Ollama.

Allows the user to pick any locally installed Ollama model for Brain/Chat,
Vision, and Voice, toggle dynamic VRAM swap / hands-free / AEC / approvals /
allowed folders, save cleanly to `~/.config/autum/config.toml` (0600), and
hot-reload the running Autum runtime without restarting.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Signal, Slot

from autum import __version__
from autum.capabilities import default_data_dir
from autum.config import Config, default_config_path
from autum.diagnostics import query_ollama_models
from autum.personas import (
    ORB_STYLES,
    ORB_STYLE_LABELS,
    PersonaStore,
    StylePreferences,
    compose_persona_layer,
)

# Ensure QML module `Autum 1.0` (`FaceCloud`) is registered whenever SettingsWindow.qml is loaded.
try:  # pragma: no cover - optional headless safeguard
    from autum.presence.cloud_item import register_qml_types as _register_qml_types

    _register_qml_types()
except Exception:
    pass

log = logging.getLogger("autum.presence.settings_bridge")


def _presence_state_path(config_path: Path | None = None) -> Path:
    base = (config_path or default_config_path()).parent
    return base / "presence.json"


class SettingsBridge(QObject):
    """QML-accessible bridge for Autum Settings & persisted orb position."""

    diagnosticsReady = Signal("QVariantMap")
    modelsReady = Signal("QVariantList")
    visionProbeReady = Signal("QVariantMap")
    audioDevicesReady = Signal("QVariantMap")
    micTestReady = Signal("QVariantMap")
    setupStatusReady = Signal("QVariantMap")
    pullProgress = Signal("QVariantMap")
    speechCppStatusReady = Signal("QVariantMap")
    voiceTestReady = Signal("QVariantMap")

    def __init__(
        self,
        model: Any | None = None,
        *,
        config_path: Path | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._model = model
        self._config_path = config_path
        self._seq_lock = threading.Lock()
        self._models_seq = 0
        self._vision_probe_seq = 0
        self._diag_seq = 0
        self._audio_seq = 0
        self._mic_test_seq = 0
        self._setup_seq = 0
        self._speech_cpp_seq = 0
        self._voice_test_seq = 0
        self._voice_proc: subprocess.Popen[bytes] | None = None
        self._last_memory_health: dict[str, Any] | None = None

    def _safe_emit(self, signal: Any, payload: Any) -> None:
        """Emit a Qt signal from a worker thread without raising if the QObject was torn down."""
        try:
            signal.emit(payload)
        except RuntimeError:
            pass

    @Slot(result=str)
    def appVersion(self) -> str:
        return __version__

    @Slot(result="QVariantMap")
    def loadSettings(self) -> dict[str, Any]:
        try:
            return Config.load(self._config_path).to_dict()
        except Exception as exc:
            fallback = Config().to_dict()
            fallback["_load_error"] = f"Invalid config.toml ({exc}); saving will back up to config.toml.corrupt"
            return fallback

    @Slot(result="QVariantMap")
    def defaultSettings(self) -> dict[str, Any]:
        return Config().to_dict()

    @Slot("QVariantMap", result="QVariantMap")
    def saveAndApply(self, raw: dict[str, Any]) -> dict[str, Any]:
        prev: Config | None = None
        try:
            prev = Config.load(self._config_path)
        except Exception:
            prev = None
        try:
            allowed_dirs = [str(p).strip() for p in (raw.get("allowed_read_dirs") or []) if str(p).strip()]
            excluded = [str(w).strip() for w in (raw.get("excluded_windows") or []) if str(w).strip()]
            integrations = [str(i).strip() for i in (raw.get("enabled_integrations") or []) if str(i).strip()]
            cfg = Config(
                mode=str(raw.get("mode", "push_to_talk")),
                aec=bool(raw.get("aec", False)),
                silence_ms=int(raw.get("silence_ms", 700)),
                instant_silence_ms=int(raw.get("instant_silence_ms", 260)),
                barge_in_ms=int(raw.get("barge_in_ms", 256)),
                max_history=int(raw.get("max_history", 20)),
                max_context_chars=int(raw.get("max_context_chars", 10_000)),
                ollama_url=str(raw.get("ollama_url", "http://127.0.0.1:11434")).strip(),
                model=str(raw.get("model", "lfm3-omni:2b")).strip(),
                chat_model=str(raw.get("chat_model", "gemma4:12b")).strip(),
                vision_model=str(raw.get("vision_model", "qwen3-vl:8b")).strip(),
                grounding_model=str(raw.get("grounding_model", "")).strip(),
                dynamic_swap=bool(raw.get("dynamic_swap", True)),
                chat_think=bool(raw.get("chat_think", False)),
                chat_num_ctx=int(raw.get("chat_num_ctx", 16_384)),
                auto_memory=bool(raw.get("auto_memory", True)),
                web_search=bool(raw.get("web_search", False)),
                searxng_url=str(raw.get("searxng_url", "")).strip(),
                voice=str(raw.get("voice", Config.voice)).strip(),
                voice_backend=str(raw.get("voice_backend", "ollama")).strip().lower(),
                persona=str(raw.get("persona", "autum")).strip().lower() or "autum",
                persona_auto_voice=bool(raw.get("persona_auto_voice", True)),
                style_verbosity=str(raw.get("style_verbosity", "balanced")).strip().lower(),
                style_warmth=str(raw.get("style_warmth", "balanced")).strip().lower(),
                style_humor=str(raw.get("style_humor", "dry_wit")).strip().lower(),
                style_directness=str(raw.get("style_directness", "balanced")).strip().lower(),
                style_custom_instructions=str(raw.get("style_custom_instructions", "")).strip(),
                speech_url=str(raw.get("speech_url", "http://127.0.0.1:8091")).strip(),
                speech_tts_model=str(raw.get("speech_tts_model", "qwen3-tts-1.7b:q6_k")).strip(),
                speech_asr_model=str(raw.get("speech_asr_model", "qwen3-asr-0.6b")).strip(),
                speech_asr_language=str(raw.get("speech_asr_language", "en")).strip(),
                speech_voice=str(raw.get("speech_voice", "ryan")).strip(),
                speech_instructions=str(raw.get("speech_instructions", "Warm, deep, confident")).strip(),
                speech_denoise=bool(raw.get("speech_denoise", False)),
                audio_input=str(raw.get("audio_input", "")).strip(),
                audio_output=str(raw.get("audio_output", "")).strip(),
                log_level=str(raw.get("log_level", "INFO")).strip().upper(),
                data_dir=str(raw.get("data_dir", "")).strip(),
                allowed_read_dirs=tuple(allowed_dirs),
                enabled_integrations=tuple(integrations),
                excluded_windows=tuple(excluded),
                require_reversible_approval=bool(raw.get("require_reversible_approval", False)),
                approval_timeout_s=float(raw.get("approval_timeout_s", 20.0)),
                early_asr=bool(raw.get("early_asr", True)),
                instant_commands=bool(raw.get("instant_commands", True)),
                desktop_control=bool(raw.get("desktop_control", True)),
                remote_desktop_control=bool(raw.get("remote_desktop_control", False)),
                persist_portal_session=bool(raw.get("persist_portal_session", False)),
                human_takeover_pause=bool(raw.get("human_takeover_pause", True)),
                control_mode=str(raw.get("control_mode", "background")).strip().lower() or "background",
            )
            saved = cfg.save(self._config_path)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        restart_fields: list[str] = []
        if prev is not None:
            if cfg.aec != prev.aec:
                restart_fields.append("AEC")
            if cfg.enabled_integrations != prev.enabled_integrations:
                restart_fields.append("integrations")
            if cfg.data_dir != prev.data_dir:
                restart_fields.append("data folder")
        applied_live = False
        if self._model is not None:
            try:
                active_p = self._persona_store(cfg).resolve(cfg.persona)
                if hasattr(self._model, "set_local_persona"):
                    self._model.set_local_persona(active_p.to_dict())
            except Exception:
                pass
            applied_live = bool(getattr(self._model, "_connected", False))
            self._model.reloadConfig()
        return {
            "ok": True,
            "path": str(saved),
            "restart_required": restart_fields,
            "applied_live": applied_live,
        }

    @Slot(str)
    def setControlModeAndPersist(self, mode: str) -> None:
        if mode not in ("dry_run", "background", "drive", "guide"):
            return
        # Save to disk before emitting setControlMode so any concurrent reload reads the new mode.
        try:
            current = Config.load(self._config_path)
            updated = dataclasses.replace(current, control_mode=mode)
            updated.save(self._config_path)
        except Exception:
            pass
        if self._model is not None:
            self._model.setControlMode(mode)

    @Slot(str)
    def setModeAndPersist(self, mode: str) -> None:
        if mode not in ("push_to_talk", "wake_word", "hands_free"):
            return
        if self._model is not None:
            self._model.setMode(mode)
        try:
            current = Config.load(self._config_path)
            updated = dataclasses.replace(current, mode=mode)
            updated.save(self._config_path)
        except Exception:
            pass

    @Slot(str, result="QVariantList")
    def listOllamaModels(self, ollama_url: str = "") -> list[dict[str, Any]]:
        url = (ollama_url or "").strip()
        if not url:
            try:
                url = Config.load(self._config_path).ollama_url
            except Exception:
                url = Config().ollama_url
        try:
            return query_ollama_models(url)
        except Exception:
            return []

    @Slot(str)
    def listOllamaModelsAsync(self, ollama_url: str = "") -> None:
        with self._seq_lock:
            self._models_seq += 1
            seq = self._models_seq

        def _worker() -> None:
            try:
                models = self.listOllamaModels(ollama_url)
            except Exception:
                models = []
            with self._seq_lock:
                if seq != self._models_seq:
                    return
            self._safe_emit(self.modelsReady, models)

        threading.Thread(target=_worker, daemon=True).start()

    @Slot(str)
    def probeVisionModelsAsync(self, ollama_url: str = "") -> None:
        """Probe each installed local Ollama model for vision support without blocking Qt."""
        with self._seq_lock:
            self._vision_probe_seq += 1
            seq = self._vision_probe_seq

        def _worker() -> None:
            url = (ollama_url or "").strip()
            if not url:
                try:
                    url = Config.load(self._config_path).ollama_url
                except Exception:
                    url = Config().ollama_url
            try:
                import urllib.parse

                parsed = urllib.parse.urlparse(url)
                if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                    raise ValueError("ollama_url must point to localhost")
                names = [str(m.get("name") or "").strip() for m in query_ollama_models(url) if isinstance(m, dict)]
                names = [n for n in names if n]
                if not names:
                    results: dict[str, bool] = {}
                else:
                    import httpx

                    from autum.perception import probe_vision_models

                    async def _run() -> dict[str, bool]:
                        async with httpx.AsyncClient(timeout=15.0) as client:
                            return await probe_vision_models(client, names, base_url=url)

                    results = asyncio.run(_run())
            except Exception:
                results = {}
            with self._seq_lock:
                if seq != self._vision_probe_seq:
                    return
            self._safe_emit(self.visionProbeReady, results)

        threading.Thread(target=_worker, daemon=True).start()

    @staticmethod
    def _autostart_desktop_path() -> Path:
        base = os.environ.get("XDG_CONFIG_HOME")
        root = Path(base) if base else Path.home() / ".config"
        return root / "autostart" / "autum.desktop"

    @staticmethod
    def _has_systemd_service() -> bool:
        if not shutil.which("systemctl"):
            return False
        try:
            res = subprocess.run(
                ["systemctl", "--user", "cat", "autum.service"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    @Slot(result=bool)
    def isOpenAtLogin(self) -> bool:
        """Return True if Autum is enabled via systemd user service or XDG autostart."""
        if self._has_systemd_service():
            try:
                res = subprocess.run(
                    ["systemctl", "--user", "is-enabled", "autum.service"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                    check=False,
                )
                if res.returncode == 0:
                    return True
            except (OSError, subprocess.SubprocessError):
                pass
        return self._autostart_desktop_path().is_file()

    @Slot(bool, result="QVariantMap")
    def setOpenAtLogin(self, enabled: bool) -> dict[str, Any]:
        """Enable or disable starting Autum automatically at login."""
        if self._has_systemd_service():
            action = "enable" if enabled else "disable"
            try:
                res = subprocess.run(
                    ["systemctl", "--user", action, "autum.service"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=4.0,
                    check=False,
                )
                if res.returncode == 0:
                    if not enabled:
                        self._autostart_desktop_path().unlink(missing_ok=True)
                    return {"ok": True, "enabled": enabled, "backend": "systemd"}
                err = res.stderr.decode("utf-8", errors="replace").strip()
                return {"ok": False, "error": err or f"systemctl {action} failed"}
            except (OSError, subprocess.SubprocessError) as exc:
                return {"ok": False, "error": str(exc)}
        desktop_file = self._autostart_desktop_path()
        try:
            if enabled:
                exec_bin = shutil.which("autum") or "/usr/bin/autum"
                escaped_exec = (
                    '"' + exec_bin.replace("\\", "\\\\").replace('"', '\\"').replace("$", "\\$").replace("`", "\\`") + '"'
                    if any(ch in exec_bin for ch in ' \t"$`\\')
                    else exec_bin
                )
                desktop_file.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
                content = (
                    "[Desktop Entry]\n"
                    "Type=Application\n"
                    "Name=Autum\n"
                    "Comment=Local voice assistant\n"
                    f"Exec={escaped_exec}\n"
                    "Terminal=false\n"
                    "X-GNOME-Autostart-enabled=true\n"
                )
                desktop_file.write_text(content, encoding="utf-8")
            else:
                desktop_file.unlink(missing_ok=True)
            return {"ok": True, "enabled": enabled, "backend": "xdg-autostart"}
        except OSError as exc:
            return {"ok": False, "error": str(exc)}

    @Slot(result="QVariantMap")
    def loadPosition(self) -> dict[str, Any]:
        path = _presence_state_path(self._config_path)
        if not path.is_file():
            return {"saved": False}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "margin_right" in data and "margin_bottom" in data:
                return {
                    "saved": True,
                    "margin_right": int(data["margin_right"]),
                    "margin_bottom": int(data["margin_bottom"]),
                }
        except (OSError, ValueError, TypeError):
            pass
        return {"saved": False}

    @Slot(int, int)
    def savePosition(self, margin_right: int, margin_bottom: int) -> None:
        path = _presence_state_path(self._config_path)
        parent_existed = path.parent.exists()
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if not parent_existed or path.parent.name == "autum":
            try:
                os.chmod(path.parent, 0o700)
            except OSError:
                pass
        fd, tmp_name = tempfile.mkstemp(prefix=".presence.", suffix=".tmp", dir=str(path.parent))
        tmp = Path(tmp_name)
        fd_owned = True
        try:
            os.fchmod(fd, 0o600)
            fh = os.fdopen(fd, "w", encoding="utf-8")
            fd_owned = False
            with fh:
                fh.write(json.dumps({"margin_right": int(margin_right), "margin_bottom": int(margin_bottom)}))
            tmp.replace(path)
        except Exception:
            if fd_owned:
                try:
                    os.close(fd)
                except OSError:
                    pass
            tmp.unlink(missing_ok=True)
            raise

    @Slot()
    def resetPosition(self) -> None:
        path = _presence_state_path(self._config_path)
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass

    def _diagnostics_path(self) -> Path:
        from autum.capabilities import default_data_dir

        try:
            cfg = Config.load(self._config_path)
            base = cfg.resolved_data_dir() or default_data_dir()
        except Exception:
            base = default_data_dir()
        return base / "diagnostics.jsonl"

    @Slot(result="QVariantMap")
    def runDiagnostics(self) -> dict[str, Any]:
        from autum.diagnostics import DiagnosticsLog, run_system_health_checks

        try:
            cfg = Config.load(self._config_path)
        except Exception:
            cfg = Config()
        store = DiagnosticsLog(self._diagnostics_path())
        return run_system_health_checks(cfg, problems_log=store)

    @Slot()
    def runDiagnosticsAsync(self) -> None:
        with self._seq_lock:
            self._diag_seq += 1
            seq = self._diag_seq

        def _worker() -> None:
            try:
                rep = self.runDiagnostics()
            except Exception as exc:
                rep = {
                    "overall_status": "error",
                    "checks": [
                        {
                            "section": "diagnostics",
                            "title": "Self-Diagnosis",
                            "status": "error",
                            "summary": f"Diagnostics failed: {exc}",
                            "details": "",
                            "suggestion": "Check config.toml and Ollama URL.",
                        }
                    ],
                    "recent_problems": [],
                }
            with self._seq_lock:
                if seq != self._diag_seq:
                    return
            self._safe_emit(self.diagnosticsReady, rep)

        threading.Thread(target=_worker, daemon=True).start()

    @Slot(result="QVariantMap")
    def clearProblems(self) -> dict[str, Any]:
        from autum.diagnostics import DiagnosticsLog

        with self._seq_lock:
            self._diag_seq += 1
        store = DiagnosticsLog(self._diagnostics_path())
        cleared = store.clear()
        return {"ok": True, "cleared": cleared}

    def _resolved_data_dir(self) -> Path:
        from autum.capabilities import default_data_dir

        try:
            cfg = Config.load(self._config_path)
            return cfg.resolved_data_dir() or default_data_dir()
        except Exception:
            return default_data_dir()

    # ----- Phase 1: PipeWire Audio Devices & Live Mic Test ---------------

    @Slot(result="QVariantMap")
    def listAudioDevices(self) -> dict[str, Any]:
        from autum.audio import list_pipewire_devices

        try:
            return list_pipewire_devices()
        except Exception:
            return {"inputs": [], "outputs": []}

    @Slot()
    def listAudioDevicesAsync(self) -> None:
        with self._seq_lock:
            self._audio_seq += 1
            seq = self._audio_seq

        def _worker() -> None:
            devices = self.listAudioDevices()
            with self._seq_lock:
                if seq != self._audio_seq:
                    return
            self._safe_emit(self.audioDevicesReady, devices)

        threading.Thread(target=_worker, daemon=True).start()

    @Slot(str)
    def testMicrophoneAsync(self, target: str = "") -> None:
        from autum.audio import probe_microphone_sync

        with self._seq_lock:
            self._mic_test_seq += 1
            seq = self._mic_test_seq

        def _worker() -> None:
            try:
                res = probe_microphone_sync(target=target)
            except Exception as exc:
                res = {"ok": False, "rms": 0.0, "bytes_read": 0, "device": target or "default", "error": str(exc)}
            with self._seq_lock:
                if seq != self._mic_test_seq:
                    return
            self._safe_emit(self.micTestReady, res)

        threading.Thread(target=_worker, daemon=True).start()

    # ----- Phase 2: Memory, Notes & Transcript Viewer --------------------

    @Slot(result="QVariantMap")
    def loadMemoryAndNotes(self) -> dict[str, Any]:
        from autum.capabilities import NotesStore
        from autum.diagnostics import TranscriptLog
        from autum.memory import MemoryStore

        data_dir = self._resolved_data_dir()
        memories: list[dict[str, Any]] = []
        notes: list[dict[str, Any]] = []
        transcript: list[dict[str, Any]] = []
        memory_health: dict[str, Any] = {
            "backup_stale": False,
            "backup_error": "",
            "recovered_from_backup": False,
            "corrupt_backup": "",
            "load_failed": False,
        }
        try:
            mem_store = MemoryStore(data_dir / "memory.json")
            memories = [m.to_dict() for m in mem_store.list_all()]
            memory_health = {
                "backup_stale": bool(mem_store.backup_stale),
                "backup_error": str(mem_store.backup_error or ""),
                "recovered_from_backup": bool(mem_store.recovered_from_backup),
                "corrupt_backup": str(mem_store.corrupt_backup.name) if mem_store.corrupt_backup else "",
                "load_failed": False,
            }
            if memory_health["backup_stale"] or memory_health["recovered_from_backup"]:
                self._last_memory_health = dict(memory_health)
        except Exception as exc:
            memory_health["load_failed"] = True
            self._last_memory_health = dict(memory_health)
            log.warning(
                "failed loading persistent memories for Settings UI "
                "(subsystem=presence.settings_bridge operation=load_memories exc_type=%s)",
                type(exc).__name__,
                exc_info=True,
            )
        try:
            notes_store = NotesStore(data_dir)
            for title in notes_store.list_notes():
                try:
                    item = notes_store.read(title)
                    notes.append({"title": title, "content": str(item.get("content") or "")[:300]})
                except Exception as exc:
                    log.debug(
                        "failed reading note metadata (subsystem=presence.settings_bridge operation=read_note exc_type=%s)",
                        type(exc).__name__,
                    )
                    notes.append({"title": title, "content": ""})
        except Exception as exc:
            log.warning(
                "failed listing notes for Settings UI "
                "(subsystem=presence.settings_bridge operation=load_notes exc_type=%s)",
                type(exc).__name__,
                exc_info=True,
            )
        try:
            transcript = TranscriptLog(data_dir / "transcript.jsonl").recent(20)
        except Exception as exc:
            log.warning(
                "failed reading transcript for Settings UI "
                "(subsystem=presence.settings_bridge operation=load_transcript exc_type=%s)",
                type(exc).__name__,
                exc_info=True,
            )
        return {
            "memories": memories,
            "notes": notes,
            "transcript": transcript,
        }

    @Slot(result="QVariantMap")
    def loadMemoryHealth(self) -> dict[str, Any]:
        """Return backup-recovery and stale-backup health status for the Settings Memory tab."""
        from autum.memory import MemoryStore

        data_dir = self._resolved_data_dir()
        mem_path = data_dir / "memory.json"
        bak_path = data_dir / "memory.json.bak"
        corrupt_files = sorted(data_dir.glob("memory.json.corrupt.*")) if data_dir.is_dir() else []
        try:
            mem_store = MemoryStore(mem_path)
            health = {
                "backup_stale": bool(mem_store.backup_stale),
                "backup_error": str(mem_store.backup_error or ""),
                "recovered_from_backup": bool(mem_store.recovered_from_backup),
                "corrupt_backup": (
                    str(mem_store.corrupt_backup.name)
                    if mem_store.corrupt_backup
                    else (corrupt_files[-1].name if corrupt_files else "")
                ),
                "has_backup": bak_path.is_file(),
                "load_failed": False,
            }
            prev = self._last_memory_health
            if prev is not None:
                if prev.get("backup_stale") and not health["backup_stale"]:
                    health["backup_stale"] = True
                    health["backup_error"] = str(prev.get("backup_error") or "")
                if prev.get("recovered_from_backup") and not health["recovered_from_backup"]:
                    health["recovered_from_backup"] = True
                    if prev.get("corrupt_backup") and not health["corrupt_backup"]:
                        health["corrupt_backup"] = str(prev["corrupt_backup"])
            return health
        except Exception as exc:
            log.warning(
                "failed reading memory health for Settings UI "
                "(subsystem=presence.settings_bridge operation=load_memory_health exc_type=%s)",
                type(exc).__name__,
                exc_info=True,
            )
            return {
                "backup_stale": True,
                "backup_error": type(exc).__name__,
                "recovered_from_backup": False,
                "corrupt_backup": corrupt_files[-1].name if corrupt_files else "",
                "has_backup": bak_path.is_file(),
                "load_failed": True,
            }

    @Slot(str, result="QVariantMap")
    def deleteMemory(self, identifier: str) -> dict[str, Any]:
        from autum.memory import MemoryStore

        try:
            store = MemoryStore(self._resolved_data_dir() / "memory.json")
            removed = store.delete(identifier)
            stale = bool(store.backup_stale)
            err = str(store.backup_error or "")
            if stale:
                self._last_memory_health = {
                    "backup_stale": True,
                    "backup_error": err,
                    "recovered_from_backup": bool(store.recovered_from_backup),
                    "corrupt_backup": str(store.corrupt_backup.name) if store.corrupt_backup else "",
                    "load_failed": False,
                }
            elif self._last_memory_health is not None:
                self._last_memory_health["backup_stale"] = False
                self._last_memory_health["backup_error"] = ""
            return {
                "ok": True,
                "key": removed.key,
                "backup_stale": stale,
                "backup_error": err,
            }
        except Exception as exc:
            log.warning(
                "failed deleting memory from Settings UI "
                "(subsystem=presence.settings_bridge operation=delete_memory exc_type=%s)",
                type(exc).__name__,
                exc_info=True,
            )
            return {"ok": False, "error": str(exc)}

    @Slot(str, result="QVariantMap")
    def deleteNote(self, title: str) -> dict[str, Any]:
        from autum.capabilities import NotesStore

        try:
            store = NotesStore(self._resolved_data_dir())
            store.delete(title)
            return {"ok": True, "title": title}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    @Slot(result="QVariantMap")
    def clearTranscript(self) -> dict[str, Any]:
        from autum.diagnostics import TranscriptLog

        try:
            cleared = TranscriptLog(self._resolved_data_dir() / "transcript.jsonl").clear()
            return {"ok": True, "cleared": cleared}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # ----- Phase 4: First-Run Setup & Model Pull -------------------------

    @Slot(result="QVariantMap")
    def setupStatus(self) -> dict[str, Any]:
        import http.client
        import urllib.error
        import urllib.parse
        import urllib.request
        from autum.diagnostics import gpu_vram_gb

        cfg_path = self._config_path or default_config_path()
        try:
            cfg = Config.load(cfg_path)
        except Exception:
            cfg = Config()

        ollama_reachable = False
        try:
            parsed = urllib.parse.urlparse(cfg.ollama_url)
            port = parsed.port
            if (
                parsed.scheme == "http"
                and parsed.hostname in ("127.0.0.1", "localhost", "::1")
                and (port is None or 1 <= port <= 65535)
            ):
                with urllib.request.urlopen(f"{cfg.ollama_url.rstrip('/')}/api/tags", timeout=2.0) as resp:
                    if resp.status == 200:
                        ollama_reachable = True
        except (OSError, ValueError, urllib.error.URLError, http.client.HTTPException):
            ollama_reachable = False

        installed = query_ollama_models(cfg.ollama_url) if ollama_reachable else []
        installed_names = {str(m.get("name") or "") for m in installed}

        def _has(name: str) -> bool:
            cands = {name} if ":" in name else {name, f"{name}:latest"}
            return bool(cands & installed_names)

        req_tuple = (
            (cfg.resolved_chat_model(), cfg.resolved_vision_model())
            if cfg.voice_backend == "speech_cpp"
            else (cfg.model, cfg.resolved_chat_model(), cfg.resolved_vision_model())
        )
        required = list(dict.fromkeys(req_tuple))
        missing = [m for m in required if not _has(m)] if ollama_reachable else []
        vram = gpu_vram_gb()
        if vram is not None and vram < 12.0:
            recommended = {"voice": "lfm3-omni:2b", "chat": "gemma4:4b", "vision": "lfm3-omni:2b"}
        else:
            recommended = {"voice": "lfm3-omni:2b", "chat": "gemma4:12b", "vision": "qwen3-vl:8b"}
        return {
            "first_run": not cfg_path.is_file(),
            "ollama_reachable": ollama_reachable,
            "vram_gb": vram or 0.0,
            "missing_models": missing,
            "recommended": recommended,
        }

    @Slot()
    def setupStatusAsync(self) -> None:
        with self._seq_lock:
            self._setup_seq += 1
            seq = self._setup_seq

        def _worker() -> None:
            try:
                st = self.setupStatus()
            except Exception:
                st = {"first_run": False, "ollama_reachable": False, "vram_gb": 0.0, "missing_models": [], "recommended": {}}
            with self._seq_lock:
                if seq != self._setup_seq:
                    return
            self._safe_emit(self.setupStatusReady, st)

        threading.Thread(target=_worker, daemon=True).start()

    @Slot(str, str)
    def pullModelAsync(self, model_name: str, ollama_url: str = "") -> None:
        import urllib.parse
        import urllib.request

        name = (model_name or "").strip()
        if not name:
            self._safe_emit(self.pullProgress, {"model": "", "status": "error", "percent": 0, "done": True, "error": "empty model name"})
            return
        url = (ollama_url or "").strip()
        if not url:
            try:
                url = Config.load(self._config_path).ollama_url
            except Exception:
                url = Config().ollama_url
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            self._safe_emit(self.pullProgress, {"model": name, "status": "error", "percent": 0, "done": True, "error": "ollama_url must be localhost"})
            return

        def _worker() -> None:
            endpoint = f"{url.rstrip('/')}/api/pull"
            payload = json.dumps({"name": name, "stream": True}).encode("utf-8")
            req = urllib.request.Request(endpoint, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            emitted_done = False
            try:
                self._safe_emit(self.pullProgress, {"model": name, "status": f"Starting pull for {name}...", "percent": 0, "done": False, "error": ""})
                with urllib.request.urlopen(req, timeout=600) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except ValueError:
                            continue
                        if data.get("error"):
                            emitted_done = True
                            self._safe_emit(self.pullProgress, {"model": name, "status": "error", "percent": 0, "done": True, "error": str(data["error"])})
                            return
                        total = int(data.get("total") or 0)
                        completed = int(data.get("completed") or 0)
                        pct = int(round((completed / total) * 100)) if total > 0 else 0
                        status = str(data.get("status") or "downloading")
                        done = status == "success"
                        if done:
                            emitted_done = True
                        self._safe_emit(self.pullProgress, {"model": name, "status": status, "percent": 100 if done else pct, "done": done, "error": ""})
                if not emitted_done:
                    self._safe_emit(self.pullProgress, {"model": name, "status": "success", "percent": 100, "done": True, "error": ""})
            except Exception as exc:
                self._safe_emit(self.pullProgress, {"model": name, "status": "error", "percent": 0, "done": True, "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()

    # ----- v1.2: Modular speech.cpp Status & Live Voice Preview ----------

    @Slot(str, str, str, bool)
    def checkSpeechCppAsync(
        self,
        speech_url: str = "",
        tts_model: str = "qwen3-tts-1.7b:q6_k",
        asr_model: str = "qwen3-asr-0.6b",
        denoise: bool = False,
    ) -> None:
        from autum.speech_cpp import query_speech_cpp_status, speech_serve_hint

        with self._seq_lock:
            self._speech_cpp_seq += 1
            seq = self._speech_cpp_seq

        url = (speech_url or "http://127.0.0.1:8091").strip()
        tts = (tts_model or "qwen3-tts-1.7b:q6_k").strip()
        asr = (asr_model or "qwen3-asr-0.6b").strip()

        def _worker() -> None:
            try:
                st = query_speech_cpp_status(url, timeout_s=2.0)
                st["hint"] = speech_serve_hint(tts, asr, url, denoise=denoise)
            except Exception as exc:
                st = {
                    "reachable": False,
                    "binary": "",
                    "models": [],
                    "tasks": [],
                    "error": str(exc),
                    "hint": speech_serve_hint(tts, asr, "http://127.0.0.1:8091", denoise=denoise),
                }
            with self._seq_lock:
                if seq != self._speech_cpp_seq:
                    return
            self._safe_emit(self.speechCppStatusReady, st)

        threading.Thread(target=_worker, daemon=True).start()

    @Slot("QVariantMap")
    def testVoiceAsync(self, raw: dict[str, Any]) -> None:
        import array
        import select
        import urllib.error
        import urllib.parse
        import urllib.request
        from autum.speech_cpp import _StreamResampler, _error_param

        with self._seq_lock:
            self._voice_test_seq += 1
            seq = self._voice_test_seq
            prev_proc, self._voice_proc = self._voice_proc, None
        if prev_proc is not None and prev_proc.poll() is None:
            try:
                prev_proc.kill()
            except OSError:
                pass

        backend = str(raw.get("voice_backend") or "ollama").strip().lower()
        out_target = str(raw.get("audio_output") or "").strip()

        def _worker() -> None:
            t0 = time.monotonic()
            ttfa_ms: float | None = None
            try:
                if backend == "speech_cpp":
                    base = str(raw.get("speech_url") or "http://127.0.0.1:8091").strip().rstrip("/")
                    parsed = urllib.parse.urlparse(base)
                    _ = parsed.port
                    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                        raise ValueError("speech_url must point to localhost")
                    tts_model = str(raw.get("speech_tts_model") or "qwen3-tts-1.7b:q6_k").strip()
                    speaker = str(raw.get("speech_voice") or "ryan").strip() or "ryan"
                    inst = str(raw.get("speech_instructions") or "").strip()
                    sample_text = str(raw.get("sample_text") or "Autum voice engine ready.").strip()[:240] or "Autum voice engine ready."
                    body: dict[str, Any] = {
                        "input": sample_text,
                        "voice": speaker,
                        "response_format": "pcm",
                    }
                    if inst and "0.6b" not in tts_model.lower():
                        body["instructions"] = inst
                    endpoint = f"{base}/v1/audio/speech"
                else:
                    base = str(raw.get("ollama_url") or "http://127.0.0.1:11434").strip().rstrip("/")
                    parsed = urllib.parse.urlparse(base)
                    _ = parsed.port
                    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                        raise ValueError("ollama_url must point to localhost")
                    sample_text = str(raw.get("sample_text") or "Autum voice engine ready.").strip()[:240] or "Autum voice engine ready."
                    body = {
                        "model": str(raw.get("model") or "lfm3-omni:2b").strip(),
                        "input": sample_text,
                        "voice": str(raw.get("voice") or "male-american-english").strip(),
                        "response_format": "pcm",
                    }
                    endpoint = f"{base}/v1/audio/speech"

                def _open_stream(payload_dict: dict[str, Any]):
                    req = urllib.request.Request(
                        endpoint,
                        data=json.dumps(payload_dict).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    return urllib.request.urlopen(req, timeout=20)

                cmd = ["pw-play"]
                if out_target:
                    cmd.extend(["--target", out_target])
                cmd.extend(["--raw", "--rate", "24000", "--channels", "1", "--format", "s16", "-"])
                try:
                    resp_ctx = _open_stream(body)
                except urllib.error.HTTPError as http_err:
                    err_raw = http_err.read()
                    if http_err.code == 400 and "instructions" in body and _error_param(err_raw) == "instructions":
                        fallback_body = dict(body)
                        fallback_body.pop("instructions", None)
                        resp_ctx = _open_stream(fallback_body)
                    else:
                        raise RuntimeError(f"HTTP {http_err.code}: {err_raw.decode('utf-8', errors='replace')[:160]}") from http_err
                with resp_ctx as resp:
                    try:
                        src_rate = int(resp.headers.get("X-Sample-Rate") or 24000)
                    except ValueError:
                        src_rate = 24000
                    if src_rate <= 0:
                        src_rate = 24000
                    resampler = _StreamResampler(src_rate, 24000) if src_rate not in (24000, 48000) else None
                    decim_skip = False
                    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    stale_start = False
                    with self._seq_lock:
                        if seq != self._voice_test_seq:
                            stale_start = True
                        else:
                            self._voice_proc = proc
                    if stale_start:
                        if proc.stdin is not None:
                            try:
                                proc.stdin.close()
                            except OSError:
                                pass
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                        return
                    carry = b""
                    total_pcm_bytes = 0
                    try:
                        assert proc.stdin is not None
                        stdin_fd = proc.stdin.fileno()
                        while True:
                            with self._seq_lock:
                                if seq != self._voice_test_seq:
                                    return
                            chunk = resp.read(4800)
                            if not chunk:
                                break
                            if ttfa_ms is None:
                                ttfa_ms = (time.monotonic() - t0) * 1000.0
                            buf = carry + chunk
                            if len(buf) % 2 == 1:
                                carry = buf[-1:]
                                buf = buf[:-1]
                            else:
                                carry = b""
                            if buf:
                                if src_rate == 48000:
                                    samples = array.array("h")
                                    samples.frombytes(buf)
                                    start = 1 if decim_skip else 0
                                    decim_skip = ((len(samples) - start) % 2) == 1
                                    pcm = samples[start::2].tobytes()
                                elif resampler is not None:
                                    samples = array.array("h")
                                    samples.frombytes(buf)
                                    pcm = resampler.feed(samples)
                                else:
                                    pcm = buf
                                if pcm:
                                    mv = memoryview(pcm)
                                    off = 0
                                    while off < len(mv):
                                        _, writable, _ = select.select([], [stdin_fd], [], 4.0)
                                        if not writable:
                                            raise TimeoutError("audio output stalled during voice preview")
                                        wrote = os.write(stdin_fd, mv[off : off + 4096])
                                        if wrote <= 0:
                                            raise BrokenPipeError("audio output closed during voice preview")
                                        off += wrote
                                    total_pcm_bytes += len(pcm)
                        proc.stdin.close()
                        dur_s = total_pcm_bytes / (24000 * 2)
                        proc.wait(timeout=max(10.0, dur_s + 5.0))
                    finally:
                        if proc.stdin is not None:
                            try:
                                proc.stdin.close()
                            except OSError:
                                pass
                        if proc.poll() is None:
                            try:
                                proc.kill()
                            except OSError:
                                pass
                        try:
                            proc.wait(timeout=2.0)
                        except subprocess.TimeoutExpired:
                            pass
                        with self._seq_lock:
                            if self._voice_proc is proc:
                                self._voice_proc = None
                res = {"ok": True, "ttfa_ms": round(ttfa_ms or 0.0, 1), "backend": backend, "error": ""}
            except Exception as exc:
                res = {"ok": False, "ttfa_ms": 0.0, "backend": backend, "error": str(exc)}
            with self._seq_lock:
                if seq != self._voice_test_seq:
                    return
            self._safe_emit(self.voiceTestReady, res)

        threading.Thread(target=_worker, daemon=True).start()

    # ----- Personas & Per-Persona Bubble Designs -------------------------

    def _persona_store(self, cfg: Config | None = None) -> PersonaStore:
        active = cfg
        if active is None:
            try:
                active = Config.load(self._config_path)
            except Exception:
                active = Config()
        ddir = active.resolved_data_dir() or default_data_dir()
        return PersonaStore(ddir / "personas.json")

    @Slot(result="QVariantList")
    def listPersonas(self) -> list[dict[str, Any]]:
        return [p.to_dict() for p in self._persona_store().list_all()]

    @Slot(result="QVariantList")
    def orbStyles(self) -> list[dict[str, str]]:
        return [{"id": sid, "label": ORB_STYLE_LABELS.get(sid, sid)} for sid in ORB_STYLES]

    @Slot(result="QVariantMap")
    def activePersona(self) -> dict[str, Any]:
        try:
            cfg = Config.load(self._config_path)
        except Exception:
            cfg = Config()
        return self._persona_store(cfg).resolve(cfg.persona).to_dict()

    @Slot(str, result="QVariantMap")
    def setPersonaAndPersist(self, persona_id: str) -> dict[str, Any]:
        try:
            current = Config.load(self._config_path)
        except Exception:
            current = Config()
        store = self._persona_store(current)
        persona = store.get(persona_id)
        if persona is None:
            return {"ok": False, "error": f"Unknown persona '{persona_id}'"}
        replacements: dict[str, Any] = {
            "persona": persona.id,
            "style_verbosity": persona.default_verbosity,
            "style_warmth": persona.default_warmth,
            "style_humor": persona.default_humor,
            "style_directness": persona.default_directness,
        }
        if current.persona_auto_voice:
            replacements["speech_voice"] = persona.speech_voice
            replacements["speech_instructions"] = persona.speech_instructions
            replacements["voice"] = persona.ollama_voice
        try:
            updated = dataclasses.replace(current, **replacements)
            updated.save(self._config_path)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if self._model is not None:
            if hasattr(self._model, "set_local_persona"):
                self._model.set_local_persona(persona.to_dict())
            self._model.reloadConfig()
        return {"ok": True, "persona": persona.to_dict(), "config": updated.to_dict()}

    @Slot("QVariantMap", result="QVariantMap")
    def saveCustomPersona(self, raw: dict[str, Any]) -> dict[str, Any]:
        try:
            cfg = Config.load(self._config_path)
        except Exception:
            cfg = Config()
        store = self._persona_store(cfg)
        try:
            saved = store.save_custom(raw or {})
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if cfg.persona == saved.id:
            if cfg.persona_auto_voice:
                try:
                    updated = dataclasses.replace(
                        cfg,
                        speech_voice=saved.speech_voice,
                        speech_instructions=saved.speech_instructions,
                        voice=saved.ollama_voice,
                    )
                    updated.save(self._config_path)
                except Exception as exc:
                    return {"ok": False, "error": str(exc)}
            if self._model is not None:
                if hasattr(self._model, "set_local_persona"):
                    self._model.set_local_persona(saved.to_dict())
                self._model.reloadConfig()
        return {"ok": True, "persona": saved.to_dict()}

    @Slot(str, result="QVariantMap")
    def deleteCustomPersona(self, persona_id: str) -> dict[str, Any]:
        try:
            cfg = Config.load(self._config_path)
        except Exception:
            cfg = Config()
        store = self._persona_store(cfg)
        try:
            removed = store.delete_custom(persona_id)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
        if not removed:
            return {"ok": False, "error": f"Custom persona '{persona_id}' not found"}
        reset_to = ""
        if cfg.persona == str(persona_id).strip().lower():
            fallback = store.resolve("autum")
            reset_to = fallback.id
            replacements: dict[str, Any] = {
                "persona": fallback.id,
                "style_verbosity": fallback.default_verbosity,
                "style_warmth": fallback.default_warmth,
                "style_humor": fallback.default_humor,
                "style_directness": fallback.default_directness,
            }
            if cfg.persona_auto_voice:
                replacements["speech_voice"] = fallback.speech_voice
                replacements["speech_instructions"] = fallback.speech_instructions
                replacements["voice"] = fallback.ollama_voice
            try:
                updated = dataclasses.replace(cfg, **replacements)
                updated.save(self._config_path)
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
            if self._model is not None:
                if hasattr(self._model, "set_local_persona"):
                    self._model.set_local_persona(fallback.to_dict())
                self._model.reloadConfig()
        return {"ok": True, "reset_to": reset_to}

    @Slot("QVariantMap", result=str)
    def previewPersonaPrompt(self, raw: dict[str, Any]) -> str:
        try:
            cfg = Config.load(self._config_path)
        except Exception:
            cfg = Config()
        store = self._persona_store(cfg)
        pid = str((raw or {}).get("persona") or cfg.persona).strip().lower()
        persona = store.resolve(pid)
        style = StylePreferences(
            verbosity=str((raw or {}).get("style_verbosity") or cfg.style_verbosity),
            warmth=str((raw or {}).get("style_warmth") or cfg.style_warmth),
            humor=str((raw or {}).get("style_humor") or cfg.style_humor),
            directness=str((raw or {}).get("style_directness") or cfg.style_directness),
            custom_instructions=str((raw or {}).get("style_custom_instructions") or ""),
        )
        return compose_persona_layer(persona, style)
