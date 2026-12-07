"""Automated unit and API tests for Phase 3 multi-personality, standby states, and LaunchAgent."""

import asyncio
from pathlib import Path
import threading

import httpx
import numpy as np
import pytest

from jarvis.config import Settings
from jarvis.daemon.launchagent import build_plist_dict
from jarvis.main import create_app
from jarvis.personality.registry import PersonalityProfile, PersonalityRegistry
from jarvis.voice.pipeline import VoicePipeline, _normalize_command
from jarvis.voice.states import VoiceState


def test_default_personalities_jarvis_and_friday(tmp_path: Path) -> None:
    reg = PersonalityRegistry(config_path=tmp_path / "personalities.json")
    jarvis = reg.get("jarvis")
    friday = reg.get("friday")

    assert jarvis is not None
    assert jarvis.wake_phrase == "Hey Jarvis"
    assert jarvis.voice == "bm_george"
    assert jarvis.address_user_as == "Sir"
    assert jarvis.ui_accent == "#00B4FF"

    assert friday is not None
    assert friday.wake_phrase == "Hey Friday"
    assert friday.voice == "af_heart"
    assert friday.address_user_as == "Boss"
    assert friday.ui_accent == "#FF9500"

    assert reg.find_by_wake_phrase("hey friday").id == "friday"


@pytest.mark.asyncio
async def test_custom_personality_crud_and_session_preservation(tmp_path: Path) -> None:
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )
    app = create_app(settings)
    engine = app.state.engine
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Create session history under JARVIS
        await engine.sessions.create_session(session_id="shared-ctx")
        await engine.sessions.append_message("shared-ctx", "user", "Track project Atlas.")

        # Register custom personality via API
        create_resp = await client.post(
            "/personalities",
            json={
                "id": "edgar",
                "assistant_name": "EDGAR",
                "address_user_as": "Chief",
                "personality": "Direct and concise",
                "voice": "bm_daniel",
                "macos_fallback_voice": "Daniel",
                "language": "en-gb",
                "wake_phrase": "Hey Edgar",
                "greeting": "Ready, Chief.",
                "ui_accent": "#22C55E",
            },
        )
        assert create_resp.status_code == 201
        assert create_resp.json()["id"] == "edgar"

        # Activate FRIDAY and verify session context is preserved
        act_resp = await client.post("/personalities/friday/activate")
        assert act_resp.status_code == 200
        assert act_resp.json()["active"] is True
        assert act_resp.json()["address_user_as"] == "Boss"

        sess_resp = await client.get("/sessions/shared-ctx")
        assert sess_resp.status_code == 200
        assert sess_resp.json()["messages"][0]["content"] == "Track project Atlas."

        # Disable & delete custom personality
        patch_resp = await client.patch("/personalities/edgar", json={"enabled": False})
        assert patch_resp.status_code == 200
        assert patch_resp.json()["enabled"] is False

        del_resp = await client.delete("/personalities/edgar")
        assert del_resp.status_code == 200

        # Cannot remove last remaining enabled personality
        await client.patch("/personalities/jarvis", json={"enabled": False})
        fail_del = await client.delete("/personalities/friday")
        assert fail_del.status_code == 400

    await engine.shutdown()


@pytest.mark.asyncio
async def test_pipeline_states_mute_inline_switch_and_speech_cancel(tmp_path: Path) -> None:
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        silero_vad_model_path=str(tmp_path / "missing_vad.onnx"),
    )
    app = create_app(settings)
    engine = app.state.engine

    class DummyPlayer:
        def __init__(self) -> None:
            self.is_playing = True
            self.last_stopped_at = 0.0
            self._stop_event = threading.Event()

        def stop(self) -> None:
            self._stop_event.set()
            self.is_playing = False

        def reset(self) -> None:
            self._stop_event.clear()

    player = DummyPlayer()
    pipeline = VoicePipeline(engine=engine, settings=settings, player=player)

    # Switching personality during speech cancels playback safely
    switched = await pipeline.switch_personality("friday")
    assert switched.id == "friday"
    assert player._stop_event.is_set() is True
    assert pipeline.tts.voice == "af_heart"

    # Inline wake-phrase parsing (prefix, multi-phrase, mid-sentence, and no false match on bare "Friday")
    match = pipeline._detect_inline_personality_switch("Hey Jarvis, check the status")
    assert match is not None
    prof, remainder = match
    assert prof.id == "jarvis"
    assert remainder == "check the status"

    match_wakeup = pipeline._detect_inline_personality_switch("Wake up Jarvis, daddy's home")
    assert match_wakeup is not None
    assert match_wakeup[0].id == "jarvis"
    assert match_wakeup[1] == "daddy's home"

    match_mid = pipeline._detect_inline_personality_switch("Please wake up Friday right now")
    assert match_mid is not None
    assert match_mid[0].id == "friday"
    assert match_mid[1] == "Please wake up Friday right now"

    assert pipeline._detect_inline_personality_switch("I have a meeting on Friday") is None

    # Mute transitions
    pipeline.set_muted(True)
    assert pipeline.state == VoiceState.MUTED
    assert pipeline.is_muted is True
    pipeline.set_muted(False)
    assert pipeline.state == VoiceState.STANDBY

    assert _normalize_command("Go to sleep.") == "go to sleep"
    await engine.shutdown()


def test_launchagent_plist_generation(tmp_path: Path) -> None:
    plist = build_plist_dict(project_dir=tmp_path, python_executable="/usr/bin/python3")
    assert plist["Label"] == "com.jarvis.assistant"
    assert plist["ProgramArguments"] == ["/usr/bin/python3", "-m", "jarvis.daemon.service"]
    assert plist["RunAtLoad"] is True
