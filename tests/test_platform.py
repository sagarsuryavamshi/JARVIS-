"""Tests for cross-platform path separation, hardware detection, and platform adapters."""

from pathlib import Path

import httpx
import pytest

from jarvis.config import Settings
from jarvis.main import create_app
from jarvis.platform import (
    detect_hardware_profile,
    get_platform_adapter,
    resolve_app_paths,
)
from jarvis.platform.adapters import FuturePlatformAdapter


def test_app_paths_separation_and_env_overrides(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("JARVIS_DATA_DIR", str(tmp_path / "user_data"))
    monkeypatch.setenv("JARVIS_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("JARVIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("JARVIS_LOGS_DIR", str(tmp_path / "logs"))

    paths = resolve_app_paths(bundled_mode=True)
    assert paths.data_dir == tmp_path / "user_data"
    assert paths.models_dir == tmp_path / "models"
    assert paths.config_dir == tmp_path / "cfg"
    assert paths.logs_dir == tmp_path / "logs"


def test_hardware_detection_and_platform_adapter() -> None:
    hw = detect_hardware_profile()
    assert hw.total_ram_gb > 0
    assert hw.recommended_llm in ("qwen3:4b", "qwen3:8b", "qwen3:14b")
    assert hw.recommended_num_ctx >= 4096

    adapter = get_platform_adapter()
    assert adapter.os_name == "Darwin"
    assert adapter.supports_native_automation() is True

    win_stub = FuturePlatformAdapter("Windows")
    assert win_stub.supports_native_automation() is False
    assert win_stub.is_shift_pressed() is False


@pytest.mark.asyncio
async def test_system_hardware_endpoint(tmp_path: Path) -> None:
    app = create_app(
        Settings(
            identity_config_path=str(tmp_path / "identity.json"),
            personalities_config_path=str(tmp_path / "personalities.json"),
            memory_db_path=str(tmp_path / "mem.db"),
        )
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/system/hardware")
        assert resp.status_code == 200
        data = resp.json()
        assert data["os_name"] == "Darwin"
        assert data["native_automation_supported"] is True
        assert data["recommended_llm"] == "qwen3:8b"
    await app.state.engine.shutdown()
