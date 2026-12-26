"""Targeted Phase 9.7 tests: cross-window Floating <-> Desktop sync and tray/shortcut endpoints."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from starlette.testclient import TestClient

from jarvis.config import Settings
from jarvis.core.ollama_client import OllamaStatus, OllamaStreamChunk
from jarvis.main import create_app


@pytest.mark.asyncio
async def test_phase9_7_cross_window_sync_and_tray_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
    )
    app = create_app(settings)
    bridge = app.state.desktop_bridge
    bridge.engine.ollama.check_health = AsyncMock(
        return_value=OllamaStatus(
            reachable=True,
            base_url="http://127.0.0.1:11434",
            configured_model="qwen3:8b",
            model_available=True,
            available_models=["qwen3:8b"],
        )
    )

    async def _fake_stream(*args, **kwargs):
        yield OllamaStreamChunk(content="Hello from synced backend.", done=False, model="qwen3:8b")
        yield OllamaStreamChunk(content="", done=True, model="qwen3:8b", total_duration_ms=42.0)

    bridge.engine.ollama.chat_stream = _fake_stream

    with patch.dict("os.environ", {"JARVIS_DESKTOP_TOKEN": "test-tok-97"}):
        with TestClient(app) as client:
            headers = {"X-Jarvis-Token": "test-tok-97"}

            # 1. Tray / shortcut endpoints enforce token and mutate shared backend state
            unauth = client.post("/desktop/personality/switch")
            assert unauth.status_code in (401, 403)

            sw = client.post("/desktop/personality/switch", headers=headers)
            assert sw.status_code == 200
            assert sw.json()["switched_to"] == "friday"

            # Mute/unmute toggle through REST (for Option+M & Menu Bar in Background mode)
            with patch.object(bridge, "start_voice", new=AsyncMock(return_value={"mic": {"active": True, "muted": False}})) as mock_start:
                mic_res = client.post("/desktop/mic/toggle", headers=headers)
                assert mic_res.status_code == 200
                assert mock_start.called

            # 2. Two simultaneous WebSocket clients (Main Desktop + Floating Window) share state
            with (
                client.websocket_connect("/ws/desktop?token=test-tok-97") as ws_main,
                client.websocket_connect("/ws/desktop?token=test-tok-97") as ws_float,
            ):
                # Consume initial state_update on connect
                init_main = ws_main.receive_json()
                init_float = ws_float.receive_json()
                assert init_main["event_type"] == "state_update"
                assert init_float["event_type"] == "state_update"

                # Create conversation & verify conversation_selected syncs to both windows
                created = client.post(
                    "/desktop/conversations",
                    json={"title": "Floating Sync Thread"},
                    headers=headers,
                )
                assert created.status_code == 200
                cid = created.json()["conversation"]["id"]

                seen_main = []
                seen_float = []
                for _ in range(2):
                    seen_main.append(ws_main.receive_json())
                    seen_float.append(ws_float.receive_json())

                assert any(
                    ev["event_type"] == "conversation_selected"
                    and ev["payload"]["conversation_id"] == cid
                    for ev in seen_main
                )
                assert any(
                    ev["event_type"] == "conversation_selected"
                    and ev["payload"]["conversation_id"] == cid
                    for ev in seen_float
                )

                # Draft sync relays from Floating to Main without echoing back to Floating
                ws_float.send_json(
                    {
                        "event_type": "draft_sync",
                        "request_id": "draft-1",
                        "payload": {"conversation_id": cid, "draft": "unsent floating text"},
                    }
                )
                draft_ev = None
                for _ in range(6):
                    candidate = ws_main.receive_json()
                    if candidate["event_type"] == "draft_sync":
                        draft_ev = candidate
                        break
                assert draft_ev is not None
                assert draft_ev["payload"]["draft"] == "unsent floating text"

                # Sending a message in Floating mirrors user message & reply to Main in real time
                ws_float.send_json(
                    {
                        "event_type": "send_message",
                        "request_id": "msg-sync-1",
                        "payload": {
                            "message": "Quick floating check",
                            "conversation_id": cid,
                            "user_message_id": "u-97-1",
                            "assistant_message_id": "a-97-1",
                        },
                    }
                )
                main_events = []
                float_events = []
                for _ in range(8):
                    em = ws_main.receive_json()
                    ef = ws_float.receive_json()
                    main_events.append(em["event_type"])
                    float_events.append(ef["event_type"])
                    if "chat_done" in main_events and "chat_done" in float_events:
                        break
                assert "conversation_message_added" in main_events
                assert "chat_done" in main_events
                assert "chat_done" in float_events


@pytest.mark.asyncio
async def test_natural_camera_vision_prompt_auto_opens_and_releases(tmp_path: Path) -> None:
    from jarvis.core.engine import JarvisEngine, extract_camera_vision_request
    from jarvis.vision.models import VisualObservation, VisualSource

    req = extract_camera_vision_request("See through the camera and tell me what I am wearing")
    assert req is not None
    assert req["action"] == "start_and_observe"

    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
    )
    engine = JarvisEngine(settings)
    fake_img = tmp_path / "cam_test.jpg"
    fake_img.write_bytes(b"\xff\xd8\xff\xe0test")

    def _fake_start(device_index=None):
        engine.camera._active = True
        return {"active": True, "device_index": 0, "handle_open": True}

    def _fake_stop():
        engine.camera._active = False
        return {"active": False, "device_index": 0, "handle_open": False}

    engine.camera.start = _fake_start  # type: ignore[method-assign]
    engine.camera.stop = _fake_stop  # type: ignore[method-assign]
    engine.camera.capture_frame = AsyncMock(return_value=fake_img)  # type: ignore[method-assign]
    engine.vision.analyze_image = AsyncMock(  # type: ignore[method-assign]
        return_value=VisualObservation(
            source=VisualSource.CAMERA,
            summary="You are wearing a dark hoodie.",
            confidence=0.9,
            route_used="qwen3-vl:4b",
        )
    )

    # Direct tool call still keeps Phase 7 safety invariant when camera is off
    direct = await engine.tools.execute("camera_observe", {"prompt": "What do you see?"})
    assert direct.success is False
    assert "turned off" in direct.output.lower()

    # Natural user prompt auto-opens camera, inspects, returns description, and closes camera cleanly
    reply = await engine.chat("See through the camera and tell me what I am wearing")
    assert "dark hoodie" in reply.content.lower()
    assert engine.camera.is_active is False
    await engine.shutdown()
