"""Phase 9.1 tests for DesktopBridge, WebSocket protocol, token auth, and personality sync."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from jarvis.config import Settings
from jarvis.main import create_app


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        ollama_base_url="http://127.0.0.1:11434",
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )


def test_desktop_token_auth_and_websocket_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_DESKTOP_TOKEN", "secret-session-token-123")
    app = create_app(_make_settings(tmp_path))

    with TestClient(app) as client:
        # /health remains accessible for readiness checks
        h = client.get("/health")
        assert h.status_code == 200

        # Protected endpoints reject missing or invalid token
        unauth = client.get("/desktop/state")
        assert unauth.status_code == 401

        auth = client.get("/desktop/state", headers={"X-Jarvis-Token": "secret-session-token-123"})
        assert auth.status_code == 200
        state_data = auth.json()
        assert state_data["personality"]["id"] == "jarvis"
        assert state_data["mic"]["active"] is False

        # WebSocket rejects unauthorized token and accepts matching token
        with pytest.raises(Exception):
            with client.websocket_connect("/ws/desktop?token=wrong"):
                pass

        with client.websocket_connect("/ws/desktop?token=secret-session-token-123") as ws:
            init_ev = ws.receive_json()
            assert init_ev["event_type"] == "state_update"
            assert init_ev["payload"]["personality"]["id"] == "jarvis"

            # Ping / pong structured envelope check
            ws.send_json({"event_type": "ping", "request_id": "p1", "payload": {}})
            pong = ws.receive_json()
            assert pong["event_type"] == "pong"
            assert pong["request_id"] == "p1"

            # Switch personality over WS -> updates shared engine & broadcasts state_update
            ws.send_json(
                {
                    "event_type": "switch_personality",
                    "request_id": "sw1",
                    "payload": {"personality_id": "friday"},
                }
            )
            sw_ev = ws.receive_json()
            assert sw_ev["event_type"] == "state_update"
            assert sw_ev["payload"]["personality"]["id"] == "friday"

            # Voice mute/unmute control via REST
            m_resp = client.post(
                "/voice/control",
                params={"action": "mute"},
                headers={"X-Jarvis-Token": "secret-session-token-123"},
            )
            assert m_resp.status_code == 200
            assert m_resp.json()["mic"]["muted"] is True
            assert m_resp.json()["assistant_state"] == "muted"


@pytest.mark.integration
def test_desktop_websocket_real_ollama_chat(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_DESKTOP_TOKEN", "live-ws-token-456")
    app = create_app(_make_settings(tmp_path))

    with TestClient(app) as client:
        h = client.get("/health").json()
        if not h.get("ollama_reachable"):
            pytest.skip("Ollama not running locally")

        with client.websocket_connect("/ws/desktop?token=live-ws-token-456") as ws:
            _ = ws.receive_json()  # initial state_update

            ws.send_json(
                {
                    "event_type": "send_message",
                    "request_id": "chat1",
                    "payload": {
                        "message": "Reply with one word: Ready.",
                        "session_id": "desktop_test",
                    },
                }
            )
            got_done = False
            chunks: list[str] = []
            for _ in range(120):
                ev = ws.receive_json()
                if ev["event_type"] == "chat_chunk" and ev.get("request_id") == "chat1":
                    chunks.append(ev["payload"].get("content", ""))
                elif ev["event_type"] == "chat_done" and ev.get("request_id") == "chat1":
                    got_done = True
                    assert len(ev["payload"].get("content", "")) > 0
                    break
                elif ev["event_type"] == "error":
                    pytest.fail(f"WebSocket error: {ev.get('error')}")
            assert got_done is True
