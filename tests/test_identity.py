"""Tests for the dynamic, persistent assistant identity system."""

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from jarvis.config import Settings
from jarvis.core.identity import AssistantIdentity, IdentityManager
from jarvis.main import create_app
from jarvis.personality import build_system_prompt


def test_default_identity_is_jarvis_when_file_missing(tmp_path: Path) -> None:
    cfg_path = tmp_path / "identity.json"
    manager = IdentityManager(config_path=cfg_path)
    identity = manager.get_identity()

    assert cfg_path.exists()
    assert identity.assistant_name == "J.A.R.V.I.S."
    assert identity.address_user_as == "Sir"
    assert identity.wake_word == "Hey J.A.R.V.I.S."
    assert identity.speaking_speed == 1.0


def test_load_custom_friday_identity_and_prompt(tmp_path: Path) -> None:
    cfg_path = tmp_path / "identity.json"
    cfg_path.write_text(
        json.dumps(
            {
                "assistant_name": "FRIDAY",
                "creator": "Akash",
                "address_user_as": "Sir",
                "personality": "Professional and witty",
                "voice": "British male",
                "wake_word": "Hey FRIDAY",
            }
        ),
        encoding="utf-8",
    )

    manager = IdentityManager(config_path=cfg_path)
    identity = manager.get_identity()

    assert identity.assistant_name == "FRIDAY"
    assert identity.creator == "Akash"
    assert identity.personality == "Professional and witty"
    assert identity.wake_word == "Hey FRIDAY"
    assert identity.language == "en"  # sensible default

    prompt = build_system_prompt(identity)
    assert "FRIDAY" in prompt
    assert "Akash" in prompt
    assert "Professional and witty" in prompt
    assert "J.A.R.V.I.S." not in prompt


@pytest.mark.asyncio
async def test_runtime_identity_update_persists_and_notifies_listeners(tmp_path: Path) -> None:
    cfg_path = tmp_path / "identity.json"
    manager = IdentityManager(config_path=cfg_path)

    observed = []
    manager.subscribe(lambda ident: observed.append(ident.assistant_name))

    updated = await manager.update_identity(
        {
            "assistant_name": "FRIDAY",
            "creator": "Akash",
            "speaking_speed": 1.15,
        }
    )

    assert updated.assistant_name == "FRIDAY"
    assert updated.creator == "Akash"
    assert updated.speaking_speed == 1.15
    # Default-pattern wake word auto-updates when assistant_name changes
    assert updated.wake_word == "Hey FRIDAY"
    assert observed == ["FRIDAY"]

    # Re-read from disk to confirm persistence
    reloaded = IdentityManager(config_path=cfg_path).get_identity()
    assert reloaded.assistant_name == "FRIDAY"
    assert reloaded.creator == "Akash"


@pytest.mark.asyncio
async def test_invalid_identity_updates_are_rejected(tmp_path: Path) -> None:
    cfg_path = tmp_path / "identity.json"
    manager = IdentityManager(config_path=cfg_path)

    with pytest.raises(ValidationError):
        await manager.update_identity({"assistant_name": "   "})

    with pytest.raises(ValidationError):
        await manager.update_identity({"speaking_speed": 5.0})

    # Original valid identity remains intact
    assert manager.get_identity().assistant_name == "J.A.R.V.I.S."


@pytest.mark.asyncio
async def test_api_identity_update_preserves_sessions_and_capabilities(tmp_path: Path) -> None:
    cfg_path = tmp_path / "identity.json"
    settings = Settings(identity_config_path=str(cfg_path))
    app = create_app(settings)
    engine = app.state.engine

    # Track voice/wake-word subsystem propagation
    class DummyVoice:
        def __init__(self) -> None:
            self.wake_word = ""
            self.language = ""

        def configure_wake_word(self, wake_word: str, language: str = "en") -> None:
            self.wake_word = wake_word
            self.language = language

        async def listen_once(self) -> str:
            return ""

        async def stream_transcripts(self):
            yield ""

    voice = DummyVoice()
    engine.capabilities.voice_input = voice

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Create a session with existing conversation history
        await engine.sessions.create_session(session_id="persist-1")
        await engine.sessions.append_message("persist-1", "user", "Remember project Orion.")

        # Rename assistant via API from J.A.R.V.I.S. to FRIDAY
        patch_resp = await client.patch(
            "/identity",
            json={
                "assistant_name": "FRIDAY",
                "creator": "Akash",
                "wake_word": "Hey FRIDAY",
            },
        )
        assert patch_resp.status_code == 200
        assert patch_resp.json()["assistant_name"] == "FRIDAY"

        # Health and config endpoints reflect new identity
        health = (await client.get("/health")).json()
        assert health["assistant_name"] == "FRIDAY"
        assert health["identity"]["creator"] == "Akash"

        # Voice subsystem received updated wake word
        assert voice.wake_word == "Hey FRIDAY"

        # Session and messages are completely preserved
        sess_resp = await client.get("/sessions/persist-1")
        assert sess_resp.status_code == 200
        assert sess_resp.json()["messages"][0]["content"] == "Remember project Orion."

        # External file edit + /identity/reload works at runtime
        cfg_path.write_text(
            json.dumps(
                {
                    "assistant_name": "AURA",
                    "creator": "Akash",
                    "address_user_as": "Boss",
                    "personality": "Calm and analytical",
                    "voice": "Neutral",
                    "language": "en",
                    "speaking_speed": 1.0,
                    "wake_word": "Hey AURA",
                }
            ),
            encoding="utf-8",
        )
        reload_resp = await client.post("/identity/reload")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["assistant_name"] == "AURA"
        assert voice.wake_word == "Hey AURA"

    await engine.shutdown()
