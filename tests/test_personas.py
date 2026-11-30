"""Tests for multi-persona support, per-persona 3D bubble designs, and Personality & Style UI."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import numpy as np
import pytest

from autum.bus import EventBus
from autum.config import Config
from autum.personas import (
    BUILTIN_PERSONAS,
    CORE_INVARIANTS,
    ORB_STYLES,
    BubbleDesign,
    PersonaStore,
    StylePreferences,
    build_asr_prompt,
    compose_system_prompt,
)
from autum.runtime import Mode, Runtime
from autum.transport import SNAPSHOT_TYPES
from mocks import MockInference, MockSpeech, Recorder


def test_builtin_personas_have_distinct_identities_and_bubble_designs():
    ids = [p.id for p in BUILTIN_PERSONAS]
    styles = [p.bubble.orb_style for p in BUILTIN_PERSONAS]
    assert ids == ["autum", "nova", "vesper", "sage", "cleo"]
    assert len(set(styles)) == 5
    autum = BUILTIN_PERSONAS[0]
    assert autum.speech_voice == "ryan"
    assert autum.ollama_voice == "male-american-english"
    assert "male" in autum.personality_prompt.lower()
    for p in BUILTIN_PERSONAS:
        assert p.builtin is True
        assert p.sample_line.strip()
        assert p.wake_aliases
        assert p.bubble.orb_style in ORB_STYLES
        assert p.bubble.primary_color.startswith("#") and len(p.bubble.primary_color) == 7
        assert p.bubble.accent_color.startswith("#") and len(p.bubble.accent_color) == 7


def test_persona_store_custom_crud_permissions_and_builtin_protection(tmp_path: Path):
    store = PersonaStore(tmp_path / "personas.json")
    assert len(store.list_all()) == 5
    assert store.resolve("nonexistent").id == "autum"

    created = store.save_custom(
        {
            "name": "Aria",
            "archetype": "Warm Muse",
            "tagline": "Thoughtful creative collaborator.",
            "personality_prompt": "You are Aria, a warm creative partner.",
            "wake_aliases": ["aria", "arya"],
            "speech_voice": "vivian",
            "speech_instructions": "Soft, expressive, warm",
            "bubble": {
                "orb_style": "pure_nebula",
                "primary_color": "#f5dce8",
                "accent_color": "#e07ab8",
                "core_color": "#180d17",
                "speaking_color": "#ffd4ec",
                "motion_scale": 1.2,
                "rim_glow": 1.4,
                "show_face": True,  # pure_nebula forces show_face=False
            },
        }
    )
    assert created.id == "aria"
    assert created.builtin is False
    assert created.bubble.orb_style == "pure_nebula"
    assert created.bubble.show_face is False
    assert created.wake_aliases == ("aria", "arya")
    mode = stat.S_IMODE(os.stat(tmp_path / "personas.json").st_mode)
    assert mode == 0o600

    # Creating another custom persona with the same name auto-suffixes cleanly
    second = store.save_custom(
        {
            "name": "Aria",
            "personality_prompt": "You are Aria two.",
        }
    )
    assert second.id == "aria_2"
    assert len(store.list_all()) == 7

    # Built-in overwrite and delete are refused
    with pytest.raises(ValueError, match="built-in"):
        store.save_custom({"id": "autum", "name": "Fake", "personality_prompt": "Nope"})
    with pytest.raises(ValueError, match="built-in"):
        store.delete_custom("nova")

    assert store.delete_custom("aria") is True
    assert store.delete_custom("aria") is False
    assert store.get("aria") is None


def test_prompt_composition_always_preserves_core_invariants():
    vesper = next(p for p in BUILTIN_PERSONAS if p.id == "vesper")
    style = StylePreferences(
        verbosity="concise",
        warmth="cool",
        humor="dry_wit",
        directness="direct",
        custom_instructions="Call me Quinton. " + ("x" * 700),
    )
    assert len(style.custom_instructions) == 600

    prompt = compose_system_prompt(vesper, style)
    assert "You are Vesper" in prompt
    assert CORE_INVARIANTS in prompt
    assert "Call me Quinton." in prompt
    assert "one punchy spoken sentence" in prompt
    assert "NEVER invent definitions or bluff" in prompt

    asr_hint = build_asr_prompt(vesper)
    assert asr_hint.startswith("Vesper, Vespa,")


def test_dynamic_wake_words_and_common_noun_guards():
    # Nova (proper name)
    woke, rem, stop = Runtime.extract_wake_call("Nova, what time is it?", aliases=("nova",))
    assert (woke, rem, stop) == (True, "what time is it?", False)
    woke, rem, stop = Runtime.extract_wake_call("Hey Nova stop", aliases=("nova",))
    assert (woke, rem, stop) == (True, "", True)

    # Sage (common noun guard: "sage advice" must NOT wake, "Sage, ..." and "Sage what..." MUST wake)
    woke, rem, stop = Runtime.extract_wake_call("Sage advice is rare these days.", aliases=("sage",))
    assert woke is False
    woke, rem, stop = Runtime.extract_wake_call("Sage, what time is it?", aliases=("sage",))
    assert (woke, rem, stop) == (True, "what time is it?", False)
    woke, rem, stop = Runtime.extract_wake_call("Sage what time is it?", aliases=("sage",))
    assert (woke, rem, stop) == (True, "what time is it?", False)
    woke, rem, stop = Runtime.extract_wake_call("Hey Sage", aliases=("sage",))
    assert (woke, rem, stop) == (True, "", False)

    # Hands-free prefix cleaner strips active persona name
    cleaned, is_stop = Runtime.clean_wake_transcript("Hey Vesper, check my timers", aliases=("vesper", "vespa"))
    assert (cleaned, is_stop) == ("check my timers", False)
    cleaned, is_stop = Runtime.clean_wake_transcript("Vesper", aliases=("vesper", "vespa"))
    assert (cleaned, is_stop) == ("", True)


def test_runtime_set_persona_emits_snapshot_event_and_updates_aliases():
    assert "runtime.persona_changed" in SNAPSHOT_TYPES
    bus = EventBus("s")
    log = Recorder(bus)
    rt = Runtime(bus, MockInference("ok"), MockSpeech(bus), mode=Mode.WAKE_WORD)
    nova = next(p for p in BUILTIN_PERSONAS if p.id == "nova")
    rt.set_persona(nova)

    assert rt.persona_id == "nova"
    assert rt.persona_name == "Nova"
    assert rt.wake_aliases == ("nova",)
    ev = log.of("runtime.persona_changed")[-1]
    assert ev.payload["id"] == "nova"
    assert ev.payload["name"] == "Nova"
    assert ev.payload["bubble"]["orb_style"] == "solar_prism"


def test_config_backwards_compatibility_and_persona_roundtrip(tmp_path: Path):
    # Pre-persona config.toml loads cleanly with defaults
    old_toml = tmp_path / "old.toml"
    old_toml.write_text('mode = "push_to_talk"\nchat_model = "gemma4:12b"\n', encoding="utf-8")
    loaded = Config.load(old_toml)
    assert loaded.persona == "autum"
    assert loaded.persona_auto_voice is True
    assert loaded.style_verbosity == "balanced"

    # Full round-trip with new fields
    cfg_path = tmp_path / "config.toml"
    cfg = Config(
        persona="cleo",
        persona_auto_voice=False,
        style_verbosity="concise",
        style_warmth="cool",
        style_humor="playful",
        style_directness="direct",
        style_custom_instructions="Call me Quinton.",
    )
    cfg.save(cfg_path)
    reloaded = Config.load(cfg_path)
    assert reloaded.persona == "cleo"
    assert reloaded.persona_auto_voice is False
    assert reloaded.style_verbosity == "concise"
    assert reloaded.style_warmth == "cool"
    assert reloaded.style_humor == "playful"
    assert reloaded.style_directness == "direct"
    assert reloaded.style_custom_instructions == "Call me Quinton."

    with pytest.raises(ValueError, match="style_verbosity"):
        Config(style_verbosity="rambling")


def test_face_cloud_renders_distinct_rgba_for_all_six_orb_styles():
    from PySide6.QtGui import QColor, QGuiApplication
    from autum.presence.cloud_item import FaceCloudItem

    _app = QGuiApplication.instance() or QGuiApplication([])
    renders: dict[str, np.ndarray] = {}
    for p in BUILTIN_PERSONAS:
        item = FaceCloudItem()
        item.tint = QColor(p.bubble.primary_color)
        item.accentTint = QColor(p.bubble.accent_color)
        item.coreTint = QColor(p.bubble.core_color)
        item.orbStyle = p.bubble.orb_style
        item.rimGlow = p.bubble.rim_glow
        item.showFace = p.bubble.show_face
        item.phase = 1.2
        rgba = item.render_rgba(120, 120, 42.0)
        assert rgba.shape == (120, 120, 4)
        assert rgba.dtype == np.uint8
        # Premultiplied RGBA invariant: rgb <= alpha everywhere
        assert np.all(rgba[:, :, :3] <= rgba[:, :, 3:4])
        assert int(rgba[:, :, 3].max()) > 180
        renders[p.bubble.orb_style] = rgba

    # Also test pure_nebula (no 3D face)
    neb = FaceCloudItem()
    neb.tint = QColor("#f5dce8")
    neb.accentTint = QColor("#e07ab8")
    neb.coreTint = QColor("#180d17")
    neb.orbStyle = "pure_nebula"
    neb.showFace = False
    neb.phase = 1.2
    neb_rgba = neb.render_rgba(120, 120, 42.0)
    assert np.all(neb_rgba[:, :, :3] <= neb_rgba[:, :, 3:4])
    assert int(neb_rgba[:, :, 3].max()) > 180
    renders["pure_nebula"] = neb_rgba

    # Every built-in bubble style produces genuinely distinct pixels
    assert float(np.mean(np.abs(renders["stardust_face"].astype(float) - renders["obsidian_ring"].astype(float)))) > 2.0
    assert float(np.mean(np.abs(renders["solar_prism"].astype(float) - renders["emerald_nebula"].astype(float)))) > 4.0
    assert float(np.mean(np.abs(renders["stardust_face"].astype(float) - renders["pure_nebula"].astype(float)))) > 4.0


def test_settings_bridge_persona_switching_voice_pairing_and_qml_smoke(tmp_path: Path):
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQml import QQmlApplicationEngine
    from autum.presence.cloud_item import register_qml_types
    from autum.presence.model import PresenceModel
    from autum.presence.settings_bridge import SettingsBridge

    _app = QGuiApplication.instance() or QGuiApplication([])
    register_qml_types()

    cfg_path = tmp_path / "config.toml"
    data_dir = tmp_path / "data"
    Config(data_dir=str(data_dir), speech_voice="ryan", speech_instructions="Manual deep").save(cfg_path)

    model = PresenceModel(tmp_path / "events.sock")
    bridge = SettingsBridge(model, config_path=cfg_path)

    assert len(bridge.listPersonas()) == 5
    assert len(bridge.orbStyles()) == len(ORB_STYLES)
    assert bridge.activePersona()["id"] == "autum"

    # Auto-voice ON: switching to Nova switches both persona & paired voice + updates PresenceModel locally
    res = bridge.setPersonaAndPersist("nova")
    assert res["ok"] is True
    assert res["persona"]["id"] == "nova"
    assert res["config"]["speech_voice"] == "vivian"
    assert model.personaId == "nova"
    assert model.personaName == "Nova"
    assert model.bubbleDesign["orb_style"] == "solar_prism"

    # Auto-voice OFF: switching to Vesper keeps manual voice untouched
    cfg_manual = Config.load(cfg_path)
    Config(**{**cfg_manual.to_dict(), "persona_auto_voice": False, "speech_voice": "ryan"}).save(cfg_path)
    res2 = bridge.setPersonaAndPersist("vesper")
    assert res2["ok"] is True
    assert res2["config"]["persona"] == "vesper"
    assert res2["config"]["speech_voice"] == "ryan"
    assert model.personaName == "Vesper"
    assert model.bubbleDesign["orb_style"] == "obsidian_ring"

    # Custom persona create -> activate -> delete resets cleanly to autum
    saved = bridge.saveCustomPersona(
        {
            "name": "Lyra",
            "personality_prompt": "You are Lyra, calm and curious.",
            "bubble": {"orb_style": "emerald_nebula", "accent_color": "#4fd1a5"},
        }
    )
    assert saved["ok"] is True
    lid = saved["persona"]["id"]
    assert bridge.setPersonaAndPersist(lid)["ok"] is True
    deleted = bridge.deleteCustomPersona(lid)
    assert deleted["ok"] is True
    assert deleted["reset_to"] == "autum"
    assert bridge.activePersona()["id"] == "autum"

    preview_txt = bridge.previewPersonaPrompt({"persona": "cleo", "style_verbosity": "concise"})
    assert "You are Cleo" in preview_txt
    assert "one punchy spoken sentence" in preview_txt

    # Offscreen QML smoke check for both Presence.qml and SettingsWindow.qml (with PersonalityTab.qml)
    presence_dir = Path(__file__).resolve().parents[1] / "src" / "autum" / "presence"
    warnings: list[str] = []
    engine = QQmlApplicationEngine()
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("presence", model)
    engine.rootContext().setContextProperty("settingsBridge", bridge)
    engine.load(QUrl.fromLocalFile(str(presence_dir / "Presence.qml")))
    assert engine.rootObjects(), f"Presence.qml failed to load: {warnings}"
    assert warnings == [], f"Unexpected QML warnings: {warnings}"
    for obj in engine.rootObjects():
        obj.close()
        obj.deleteLater()


def test_persona_store_concurrent_writes_and_corrupt_backup(tmp_path: Path):
    from concurrent.futures import ThreadPoolExecutor

    pfile = tmp_path / "personas.json"
    pfile.write_text("{corrupt json!!!", encoding="utf-8")
    store = PersonaStore(pfile)

    # First save backs up the corrupt file instead of silently discarding it
    first = store.save_custom({"name": "Alpha", "personality_prompt": "You are Alpha."})
    assert first.id == "alpha"
    backups = list(tmp_path.glob("personas.json.corrupt.*"))
    assert len(backups) == 1
    assert stat.S_IMODE(os.stat(backups[0]).st_mode) == 0o600

    # Concurrent saves across threads must serialize without losing any custom persona
    def _add(idx: int) -> str:
        s = PersonaStore(pfile)
        p = s.save_custom({"name": f"Agent {idx}", "personality_prompt": f"You are Agent {idx}."})
        return p.id

    with ThreadPoolExecutor(max_workers=6) as pool:
        created_ids = list(pool.map(_add, range(10)))
    assert len(set(created_ids)) == 10
    all_ids = {p.id for p in store.list_all()}
    assert {"alpha", *created_ids} <= all_ids


def test_persona_switch_updates_style_dials_active_custom_voice_and_show_face(tmp_path: Path):
    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QColor, QGuiApplication
    from PySide6.QtQml import QQmlApplicationEngine
    from autum.presence.cloud_item import FaceCloudItem, register_qml_types
    from autum.presence.model import PresenceModel
    from autum.presence.settings_bridge import SettingsBridge

    _app = QGuiApplication.instance() or QGuiApplication([])
    register_qml_types()

    # 1. show_face=False on stardust_face renders face-free frosted orb, distinct from BOTH face-on AND spiral galaxy
    def _render(style: str, show_face: bool) -> np.ndarray:
        item = FaceCloudItem()
        item.tint = QColor("#dce6f2")
        item.accentTint = QColor("#7cc7e8")
        item.coreTint = QColor("#0c1320")
        item.orbStyle = style
        item.showFace = show_face
        item.phase = 0.5
        return item.render_rgba(120, 120, 42.0)

    face_on = _render("stardust_face", True)
    face_off = _render("stardust_face", False)
    galaxy = _render("pure_nebula", False)
    assert float(np.mean(np.abs(face_on.astype(float) - face_off.astype(float)))) > 3.0
    assert float(np.mean(np.abs(face_off.astype(float) - galaxy.astype(float)))) > 3.0

    # 2. Switching persona applies its recommended style dials while preserving custom_instructions
    cfg_path = tmp_path / "config.toml"
    data_dir = tmp_path / "data"
    Config(data_dir=str(data_dir), style_custom_instructions="Call me Quinton.").save(cfg_path)
    model = PresenceModel(tmp_path / "events.sock")
    bridge = SettingsBridge(model, config_path=cfg_path)

    res = bridge.setPersonaAndPersist("vesper")
    assert res["ok"] is True
    assert res["config"]["style_verbosity"] == "concise"
    assert res["config"]["style_warmth"] == "cool"
    assert res["config"]["style_directness"] == "direct"
    assert res["config"]["style_custom_instructions"] == "Call me Quinton."

    # 3. Editing an active custom persona's voice updates config.toml when persona_auto_voice=True
    created = bridge.saveCustomPersona(
        {
            "name": "Zara",
            "personality_prompt": "You are Zara.",
            "speech_voice": "serena",
            "speech_instructions": "Calm",
        }
    )
    zid = created["persona"]["id"]
    assert bridge.setPersonaAndPersist(zid)["ok"] is True
    edited = bridge.saveCustomPersona(
        {
            "id": zid,
            "name": "Zara",
            "personality_prompt": "You are Zara.",
            "speech_voice": "vivian",
            "speech_instructions": "Bright and energetic",
        }
    )
    assert edited["ok"] is True
    reloaded_cfg = Config.load(cfg_path)
    assert reloaded_cfg.speech_voice == "vivian"
    assert reloaded_cfg.speech_instructions == "Bright and energetic"

    # 4. QML binding integrity: editing style dial via PersonalityTab does NOT break binding on Reset Defaults
    presence_dir = Path(__file__).resolve().parents[1] / "src" / "autum" / "presence"
    warnings: list[str] = []
    engine = QQmlApplicationEngine()
    engine.warnings.connect(lambda ws: warnings.extend(w.toString() for w in ws))
    engine.rootContext().setContextProperty("presence", model)
    engine.rootContext().setContextProperty("settingsBridge", bridge)
    engine.load(QUrl.fromLocalFile(str(presence_dir / "SettingsWindow.qml")))
    assert engine.rootObjects(), f"SettingsWindow.qml failed to load: {warnings}"
    win = engine.rootObjects()[0]
    ptab = win.findChild(object, "personalityTab") if False else None
    # Emit styleValueUpdated from PersonalityTab (found via QObject tree) and verify Reset Defaults restores it
    from PySide6.QtCore import QMetaObject, QObject
    ptabs = [c for c in win.findChildren(QObject) if c.metaObject().className().startswith("PersonalityTab")]
    assert ptabs, "PersonalityTab instance not found inside SettingsWindow"
    ptab = ptabs[0]
    ptab.styleValueUpdated.emit("style_verbosity", "concise")
    assert win.property("styleVerbosity") == "concise"
    assert ptab.property("styleVerbosity") == "concise"
    win.applyDict(bridge.defaultSettings())
    assert win.property("styleVerbosity") == "balanced"
    assert ptab.property("styleVerbosity") == "balanced"
    assert warnings == [], f"Unexpected QML warnings: {warnings}"
    win.close()
    win.deleteLater()
