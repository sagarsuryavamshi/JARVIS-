"""Live integration tests verifying real communication with local Ollama + qwen3:8b."""

import json
from pathlib import Path

import httpx
import pytest

from jarvis.config import Settings
from jarvis.main import create_app


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_ollama_health_and_multiturn_chat() -> None:
    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
            timeout=120.0,
        ) as client:
            health_resp = await client.get("/health")
            assert health_resp.status_code == 200
            health = health_resp.json()
            assert health["ollama_reachable"] is True
            assert health["model_available"] is True
            assert "qwen3:8b" in health["available_models"]

            # Turn 1: establish a fact in session context
            turn1 = await client.post(
                "/chat",
                json={
                    "message": "Remember this code word: TITANIUM-42. Reply briefly confirming.",
                    "options": {"num_predict": 128, "temperature": 0.2},
                },
            )
            assert turn1.status_code == 200
            data1 = turn1.json()
            session_id = data1["session_id"]
            assert len(data1["reply"]) > 0

            # Turn 2: verify multi-turn context retention
            turn2 = await client.post(
                "/chat",
                json={
                    "session_id": session_id,
                    "message": "What was the exact code word I just asked you to remember?",
                    "options": {"num_predict": 128, "temperature": 0.1},
                },
            )
            assert turn2.status_code == 200
            data2 = turn2.json()
            assert "TITANIUM-42" in data2["reply"].upper()
            assert data2["message_count"] == 4
    finally:
        await app.state.engine.shutdown()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_ollama_streaming_sse() -> None:
    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
            timeout=120.0,
        ) as client:
            chunks = []
            done_event = None
            async with client.stream(
                "POST",
                "/chat/stream",
                json={
                    "message": "Introduce yourself in one concise sentence.",
                    "options": {"num_predict": 128, "temperature": 0.4},
                },
            ) as resp:
                assert resp.status_code == 200
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    event = json.loads(line[6:])
                    if event.get("content"):
                        chunks.append(event["content"])
                    if event.get("done"):
                        done_event = event

            full_text = "".join(chunks).strip()
            assert len(full_text) > 0
            assert done_event is not None
            assert done_event["done"] is True
            assert done_event["message_count"] == 2
            assert done_event["eval_count"] is not None and done_event["eval_count"] > 0
    finally:
        await app.state.engine.shutdown()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_ollama_identity_rename_jarvis_to_friday(tmp_path: Path) -> None:
    cfg_path = tmp_path / "identity.json"
    app = create_app(
        Settings(
            identity_config_path=str(cfg_path),
            memory_db_path=str(tmp_path / "mem.db"),
        )
    )
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
            timeout=120.0,
        ) as client:
            # Turn 1 as default J.A.R.V.I.S.
            r1 = await client.post(
                "/chat",
                json={
                    "message": "Remember this project code: APOLLO-9. State your name briefly.",
                    "options": {"num_predict": 128, "temperature": 0.2},
                },
            )
            assert r1.status_code == 200
            d1 = r1.json()
            assert d1["assistant_name"] == "J.A.R.V.I.S."
            session_id = d1["session_id"]

            # Rename to FRIDAY at runtime
            rename_resp = await client.patch(
                "/identity",
                json={
                    "assistant_name": "FRIDAY",
                    "creator": "Akash",
                    "address_user_as": "Sir",
                    "personality": "Professional and witty",
                    "wake_word": "Hey FRIDAY",
                },
            )
            assert rename_resp.status_code == 200

            # Turn 2 in the SAME session: remembers APOLLO-9 and identifies as FRIDAY
            r2 = await client.post(
                "/chat",
                json={
                    "session_id": session_id,
                    "message": "State your current name, and tell me the exact project code I asked you to remember.",
                    "options": {"num_predict": 128, "temperature": 0.1},
                },
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert d2["assistant_name"] == "FRIDAY"
            assert "FRIDAY" in d2["reply"].upper()
            assert "APOLLO-9" in d2["reply"].upper()
            assert d2["message_count"] == 4
    finally:
        await app.state.engine.shutdown()
