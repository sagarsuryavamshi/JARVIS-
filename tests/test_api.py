"""FastAPI endpoint and error-handling tests."""

import httpx
import pytest

from jarvis.config import Settings
from jarvis.main import create_app


@pytest.mark.asyncio
async def test_config_and_session_endpoints() -> None:
    app = create_app(Settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        cfg_resp = await client.get("/config")
        assert cfg_resp.status_code == 200
        cfg = cfg_resp.json()
        assert cfg["ollama_model"] == "qwen3:8b"
        assert cfg["ollama_num_ctx"] == 8192

        create_resp = await client.post("/sessions", json={"session_id": "alpha"})
        assert create_resp.status_code == 201
        assert create_resp.json()["session_id"] == "alpha"

        list_resp = await client.get("/sessions")
        assert list_resp.status_code == 200
        assert any(s["session_id"] == "alpha" for s in list_resp.json())

        detail_resp = await client.get("/sessions/alpha")
        assert detail_resp.status_code == 200
        assert detail_resp.json()["messages"] == []

        clear_resp = await client.post("/sessions/alpha/clear")
        assert clear_resp.status_code == 200
        assert clear_resp.json()["cleared"] is True

        del_resp = await client.delete("/sessions/alpha")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True

        missing_resp = await client.get("/sessions/alpha")
        assert missing_resp.status_code == 404


@pytest.mark.asyncio
async def test_unreachable_ollama_returns_503_and_degraded_health() -> None:
    # Point to an unused local port to verify real connection-failure handling
    settings = Settings(ollama_base_url="http://127.0.0.1:19999")
    app = create_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health_resp = await client.get("/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "degraded"
        assert health["ollama_reachable"] is False

        chat_resp = await client.post("/chat", json={"message": "Hello"})
        assert chat_resp.status_code == 503
    await app.state.engine.shutdown()
