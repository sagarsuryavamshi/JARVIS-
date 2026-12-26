"""Targeted Phase 9.9 tests: branding assets, settings persistence across restart, reset safety, and runtime/WS integration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from starlette.testclient import TestClient

from jarvis.config import Settings
from jarvis.core.ollama_client import OllamaStatus
from jarvis.main import create_app


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
        desktop_settings_path=str(tmp_path / "desktop_settings.json"),
    )


def _patch_ollama(bridge):
    bridge.engine.ollama.check_health = AsyncMock(
        return_value=OllamaStatus(
            reachable=True,
            base_url="http://127.0.0.1:11434",
            configured_model="qwen3:8b",
            model_available=True,
            available_models=["qwen3:8b", "nomic-embed-text:latest"],
        )
    )


def test_phase9_9_check1_branding_assets_present() -> None:
    """Check 1: Verify centralized official logo artwork, PNG variants, ICO, ICNS, and tray template exist."""
    root = Path(__file__).resolve().parent.parent
    assert (root / "assets/branding/jarvis_friday_dialogue.icns").is_file()
    assert (root / "assets/branding/jarvis_friday_dialogue.png").is_file()
    for sz in (16, 32, 64, 128, 256, 512, 1024):
        assert (root / f"assets/branding/variants/icon_{sz}x{sz}.png").is_file()
    assert (root / "assets/branding/variants/icon.ico").is_file()
    assert (root / "desktop/src-tauri/icons/icon.icns").is_file()
    assert (root / "desktop/src-tauri/icons/tray-template.rgba").stat().st_size == 44 * 44 * 4
    assert (root / "desktop/public/branding/logo.png").is_file()
    assert (root / "desktop/public/favicon.png").is_file()


@pytest.mark.asyncio
async def test_phase9_9_check3_and_check4_persistence_reset_and_integration(tmp_path: Path) -> None:
    """Checks 3 & 4: Settings persist across restart, reset keeps personal data, export omits secrets, WS syncs windows."""
    cfg_settings = _make_settings(tmp_path)
    headers = {"X-Jarvis-Token": "tok-99-pers"}

    with patch.dict("os.environ", {"JARVIS_DESKTOP_TOKEN": "tok-99-pers"}):
        # First lifecycle: create personal data, update settings across categories, test WS broadcast & runtime effect
        app1 = create_app(cfg_settings)
        _patch_ollama(app1.state.desktop_bridge)
        with TestClient(app1) as c1:
            # Create a personal memory & conversation that reset MUST preserve
            mem_res = c1.post(
                "/memory",
                json={"content": "User is developing FleetCargex in Python.", "ui_category": "projects"},
                headers=headers,
            )
            assert mem_res.status_code == 200
            conv_res = c1.post(
                "/desktop/conversations",
                json={"title": "Keep Conversation"},
                headers=headers,
            )
            assert conv_res.status_code == 200
            conv_id = conv_res.json()["conversation"]["id"]

            # Connect two simulated desktop windows (main + floating) on /ws/desktop
            with (
                c1.websocket_connect("/ws/desktop?token=tok-99-pers") as ws_main,
                c1.websocket_connect("/ws/desktop?token=tok-99-pers") as ws_float,
            ):
                # Consume initial state_update snapshots
                init_main = ws_main.receive_json()
                assert init_main["event_type"] == "state_update"
                assert "desktop_settings" in init_main["payload"]
                _ = ws_float.receive_json()

                # Patch appearance (Warm Ivory + Rose orb), AI, Voice, Privacy, Shortcuts
                upd = c1.patch(
                    "/desktop/settings",
                    json={
                        "appearance": {"theme": "warm_ivory"},
                        "orb": {
                            "jarvis": {"preset": "liquid_gold", "primary": "#B45309"},
                            "animation": {"preset": "dynamic", "energy_speed": 1.45},
                        },
                        "ai": {
                            "temperature": 0.35,
                            "response_style": "concise",
                            "response_language": "hinglish",
                            "custom_instructions": "Prefer concise steps.",
                        },
                        "voice": {"jarvis_speed": 1.15, "auto_speak_replies": True},
                        "privacy": {"autonomy_mode": "assisted", "memory_enabled": True},
                    },
                    headers=headers,
                )
                assert upd.status_code == 200
                saved = upd.json()["settings"]
                assert saved["appearance"]["theme"] == "warm_ivory"
                assert saved["orb"]["jarvis"]["preset"] == "liquid_gold"

                # Both WS windows must receive settings_updated sync event cleanly
                def _next_settings_ev(ws):
                    for _ in range(4):
                        msg = ws.receive_json()
                        if msg.get("event_type") == "settings_updated":
                            return msg
                    raise AssertionError("Expected settings_updated event")

                ev_m = _next_settings_ev(ws_main)
                ev_f = _next_settings_ev(ws_float)
                assert ev_m["payload"]["settings"]["appearance"]["theme"] == "warm_ivory"
                assert ev_f["payload"]["settings"]["appearance"]["theme"] == "warm_ivory"

            # Verify runtime integration updated engine objects
            eng1 = app1.state.engine
            assert eng1.settings.temperature == pytest.approx(0.35)
            assert eng1.personalities.get("jarvis").speaking_speed == pytest.approx(1.15)
            assert eng1.agent.autonomy_mode.value == "assisted"

            # Verify system prompt reflects AI instructions/language/style
            from jarvis.core.session import Session

            sess = Session(session_id="desktop")
            sys_prompt = eng1._build_system_prompt(sess, eng1.identity)
            assert "Prefer concise steps." in sys_prompt
            assert "Hinglish" in sys_prompt

            # Verify settings export contains no tokens or memories
            exp = c1.get("/desktop/settings/export", headers=headers)
            assert exp.status_code == 200
            exp_text = exp.text
            assert "tok-99-pers" not in exp_text
            assert "FleetCargex" not in exp_text

        # Second lifecycle ("restart"): create fresh app against same paths
        app2 = create_app(cfg_settings)
        _patch_ollama(app2.state.desktop_bridge)
        with TestClient(app2) as c2:
            after_restart = c2.get("/desktop/settings", headers=headers)
            assert after_restart.status_code == 200
            restored = after_restart.json()["settings"]
            assert restored["appearance"]["theme"] == "warm_ivory"
            assert restored["orb"]["jarvis"]["preset"] == "liquid_gold"
            assert restored["ai"]["temperature"] == pytest.approx(0.35)
            assert restored["voice"]["jarvis_speed"] == pytest.approx(1.15)
            assert restored["privacy"]["autonomy_mode"] == "assisted"

            # Reset all preferences -> must revert to Midnight Black default while keeping memory & conversation!
            reset_res = c2.post(
                "/desktop/settings/reset",
                json={"confirm": True},
                headers=headers,
            )
            assert reset_res.status_code == 200
            assert reset_res.json()["settings"]["appearance"]["theme"] == "midnight_black"

            mems = c2.get("/memory", headers=headers).json()
            assert any("FleetCargex" in m["content"] for m in mems)
            convs = c2.get("/desktop/conversations", headers=headers).json()["conversations"]
            assert any(c["id"] == conv_id for c in convs)
