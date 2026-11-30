"""Commands from the presence window map to the right actions."""

import asyncio

from autum.app import command_handler, setup_audio_targets
from autum.runtime import Mode


class FakeVoice:
    def __init__(self):
        self.calls = []

    async def start(self):
        self.calls.append("start")

    async def finish(self):
        self.calls.append("finish")

    async def abort(self):
        self.calls.append("abort")


class FakeHandsFree:
    def __init__(self):
        self.calls = []

    async def start(self):
        self.calls.append("start")

    async def stop(self):
        self.calls.append("stop")


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.mode = Mode.PUSH_TO_TALK

    async def cancel(self, source="user_command"):
        self.calls.append(("cancel", source))

    def submit_text(self, text):
        self.calls.append(("text", text))

    def set_mode(self, mode):
        self.mode = mode
        self.calls.append(("mode", mode))

    def resolve_approval(self, response, **kwargs):
        self.calls.append(("approval", response, kwargs.get("source")))


def test_presence_commands():
    voice, runtime = FakeVoice(), FakeRuntime()
    handle = command_handler(runtime, voice)

    async def scenario():
        for command in [{"command": "talk_start"}, {"command": "talk_finish"}, {"command": "stop"},
                        {"command": "text", "text": "hi"}]:
            await handle(command)

    asyncio.run(scenario())
    assert voice.calls == ["start", "finish", "abort", "abort"]
    assert runtime.calls == [("cancel", "user_command"), ("text", "hi")]


def test_mode_switching_and_hands_free_manual_interrupt():
    voice, hf, runtime = FakeVoice(), FakeHandsFree(), FakeRuntime()
    handle = command_handler(runtime, voice, hf)

    async def scenario():
        await handle({"command": "set_mode", "mode": "hands_free"})
        await handle({"command": "talk_start"})   # interrupts in hands-free mode
        await handle({"command": "talk_finish"})  # no-op in hands-free mode
        await handle({"command": "set_mode", "mode": "push_to_talk"})
        await handle({"command": "talk_start"})
        await handle({"command": "approve"})
        await handle({"command": "deny"})

    asyncio.run(scenario())
    assert hf.calls == ["start", "stop"]
    assert voice.calls == ["abort", "start"]
    assert runtime.calls == [
        ("mode", Mode.HANDS_FREE),
        ("cancel", "push_to_talk"),
        ("mode", Mode.PUSH_TO_TALK),
        ("approval", "yes", "command"),
        ("approval", "no", "command"),
    ]


def test_reload_bubble_and_close_bubble_commands():
    voice, runtime = FakeVoice(), FakeRuntime()
    events = []

    async def on_reload():
        events.append("reload_config")

    async def on_reload_bubble():
        events.append("reload_bubble")

    def on_close_bubble():
        events.append("close_bubble")

    handle = command_handler(
        runtime,
        voice,
        on_reload=on_reload,
        on_reload_bubble=on_reload_bubble,
        on_close_bubble=on_close_bubble,
    )

    async def scenario():
        await handle({"command": "reload_bubble"})
        await handle({"command": "close_bubble"})

    asyncio.run(scenario())
    assert events == ["reload_config", "reload_bubble", "close_bubble"]
    assert voice.calls == ["abort"]
    assert runtime.calls == [("cancel", "user_command")]


def test_push_to_talk_stops_externally_started_hands_free_factory():
    """Regression: starting --hands-free via make_hands_free() before set_mode('push_to_talk')
    must still stop HandsFreeInput when switching to push_to_talk."""
    voice, runtime = FakeVoice(), FakeRuntime()
    runtime.mode = Mode.HANDS_FREE
    created: list[FakeHandsFree] = []
    hf_ref: list[FakeHandsFree | None] = [None]

    def make_hf():
        if hf_ref[0] is None:
            hf = FakeHandsFree()
            hf_ref[0] = hf
            created.append(hf)
        return hf_ref[0]

    handle = command_handler(
        runtime,
        voice,
        make_hf,
        peek_hands_free=lambda: hf_ref[0],
    )

    async def scenario():
        # Simulate --hands-free startup creating and starting hands_free before any set_mode command
        await make_hf().start()
        # Switching to push_to_talk (e.g. via orb menu or Settings reload) must stop it
        await handle({"command": "set_mode", "mode": "push_to_talk"})
        # Switching back to hands_free and then push_to_talk again must reuse the same instance
        await handle({"command": "set_mode", "mode": "hands_free"})
        await handle({"command": "set_mode", "mode": "push_to_talk"})

    asyncio.run(scenario())
    assert len(created) == 1
    assert created[0].calls == ["start", "stop", "start", "stop"]
    assert runtime.mode is Mode.PUSH_TO_TALK


def test_push_to_talk_does_not_lazily_instantiate_hands_free_factory():
    """Switching to push_to_talk when hands_free was never created must not call the factory."""
    voice, runtime = FakeVoice(), FakeRuntime()
    factory_calls = 0

    def make_hf():
        nonlocal factory_calls
        factory_calls += 1
        return FakeHandsFree()

    handle = command_handler(
        runtime,
        voice,
        make_hf,
        peek_hands_free=lambda: None,
    )

    asyncio.run(handle({"command": "set_mode", "mode": "push_to_talk"}))
    assert factory_calls == 0
    assert runtime.mode is Mode.PUSH_TO_TALK


def test_setup_audio_targets_skips_and_rolls_back_aec_when_mic_stalls():
    class FakeAec:
        source = "autum_aec_source"
        sink = "autum_aec_sink"

        def __init__(self):
            self.calls = []

        async def start(self):
            self.calls.append("start")
            return True

        async def stop(self):
            self.calls.append("stop")

    async def scenario():
        # 1. Raw mic is dead -> AEC must NEVER be loaded
        aec1 = FakeAec()
        res1 = await setup_audio_targets(
            use_aec=True,
            in_target="raw_in",
            out_target="raw_out",
            make_aec=lambda: aec1,
            check_mic=lambda target=None: asyncio.sleep(0, result=False),
            log_fn=lambda _m: None,
        )
        assert res1 == (None, "raw_in", "raw_out", False)
        assert aec1.calls == []

        # 2. Raw mic OK, but AEC source stalls -> AEC must be unloaded immediately
        aec2 = FakeAec()

        async def _check_stalled_aec(target=None):
            return target != "autum_aec_source"

        res2 = await setup_audio_targets(
            use_aec=True,
            in_target="raw_in",
            out_target="raw_out",
            make_aec=lambda: aec2,
            check_mic=_check_stalled_aec,
            log_fn=lambda _m: None,
        )
        assert res2 == (None, "raw_in", "raw_out", True)
        assert aec2.calls == ["start", "stop"]

        # 3. Both raw mic and AEC source healthy -> AEC stays active
        aec3 = FakeAec()
        res3 = await setup_audio_targets(
            use_aec=True,
            in_target="raw_in",
            out_target="raw_out",
            make_aec=lambda: aec3,
            check_mic=lambda target=None: asyncio.sleep(0, result=True),
            log_fn=lambda _m: None,
        )
        assert res3 == (aec3, "autum_aec_source", "autum_aec_sink", True)
        assert aec3.calls == ["start"]

    asyncio.run(scenario())
