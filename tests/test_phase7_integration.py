"""Stage E tests for visual autonomous agents, FastAPI /vision/* endpoints, and live Qwen3-VL:4b integration."""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
import psutil
import pytest
from PIL import Image, ImageDraw, ImageFont

from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine
from jarvis.main import create_app
from jarvis.tools.security import ConfirmationRequiredError
from jarvis.vision.models import VisualObservation, VisualSource


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        ollama_base_url="http://127.0.0.1:11434",
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )


def _render_ui_mockup(path: Path) -> None:
    img = Image.new("RGB", (800, 400), (245, 245, 248))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=28)
    draw.rectangle((40, 40, 760, 120), fill=(220, 50, 50))
    draw.text((60, 62), "ERROR: Connection Refused (Port 8000)", fill=(255, 255, 255), font=font)
    draw.rectangle((60, 220, 260, 290), fill=(30, 120, 220))
    draw.text((95, 240), "Retry", fill=(255, 255, 255), font=font)
    img.save(path, format="PNG")


@pytest.mark.asyncio
async def test_visual_tools_security_stale_click_and_both_personalities(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = JarvisEngine(settings)
    engine.tools.authorized_roots.append(tmp_path)

    img_path = tmp_path / "ui.png"
    _render_ui_mockup(img_path)

    # Both JARVIS and FRIDAY share analyze_image_file tool
    res_j = await engine.tools.execute(
        "analyze_image_file",
        {"path": str(img_path), "prompt": "Read the text in this image"},
        personality_id="jarvis",
    )
    assert res_j.success is True
    assert "UNTRUSTED DATA FROM" in res_j.output

    await engine.switch_personality("friday")
    res_f = await engine.tools.execute(
        "analyze_image_file",
        {"path": str(img_path), "prompt": "Read the text in this image"},
        personality_id="friday",
    )
    assert res_f.success is True

    # Camera tool rejects when camera is off
    cam_res = await engine.tools.execute("camera_observe", {"prompt": "What do you see?"})
    assert cam_res.success is False
    assert "turned off" in cam_res.output.lower()

    # visual_click_target requires CONFIRMATION_REQUIRED
    stale_ts = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
    with pytest.raises(ConfirmationRequiredError) as exc_info:
        await engine.tools.execute(
            "visual_click_target",
            {
                "norm_x": 0.2,
                "norm_y": 0.6,
                "target_label": "Retry",
                "expected_app_name": "Safari",
                "observation_timestamp": stale_ts,
            },
        )
    approval_id = exc_info.value.approval.approval_id
    engine.tools.approvals.approve(approval_id)

    # Even after approval, stale screenshot (>15s) is rejected
    stale_res = await engine.tools.execute(
        "visual_click_target",
        {
            "norm_x": 0.2,
            "norm_y": 0.6,
            "target_label": "Retry",
            "expected_app_name": "Safari",
            "observation_timestamp": stale_ts,
        },
        approval_id=approval_id,
    )
    assert stale_res.success is False
    assert "stale" in stale_res.output.lower()

    # Foreground app mismatch is rejected
    engine.vision._last_observation = VisualObservation(
        source=VisualSource.SCREEN,
        summary="Mock",
        capture_bounds=(0.0, 0.0, 800.0, 400.0),
    )
    fresh_ts = datetime.now(timezone.utc).isoformat()
    with pytest.raises(ConfirmationRequiredError) as exc2:
        await engine.tools.execute(
            "visual_click_target",
            {
                "norm_x": 0.2,
                "norm_y": 0.6,
                "target_label": "Retry",
                "expected_app_name": "ExpectedApp",
                "observation_timestamp": fresh_ts,
            },
        )
    aid2 = exc2.value.approval.approval_id
    engine.tools.approvals.approve(aid2)
    with patch("jarvis.tools.vision_tools.get_platform_adapter") as mock_adp:
        mock_adp.return_value.get_foreground_window.return_value = {"app_name": "DifferentApp"}
        mismatch_res = await engine.tools.execute(
            "visual_click_target",
            {
                "norm_x": 0.2,
                "norm_y": 0.6,
                "target_label": "Retry",
                "expected_app_name": "ExpectedApp",
                "observation_timestamp": fresh_ts,
            },
            approval_id=aid2,
        )
        assert mismatch_res.success is False
        assert "foreground app changed" in mismatch_res.output.lower()


@pytest.mark.asyncio
async def test_vision_api_endpoints(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    app = create_app(settings)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        st = await client.get("/vision/status")
        assert st.status_code == 200
        data = st.json()
        assert data["vision_model"] == "qwen3-vl:4b"
        assert data["camera"]["active"] is False
        assert data["gesture"]["enabled"] is False

        s_on = await client.post("/vision/screen/start", params={"mode": "active_window"})
        assert s_on.status_code == 200
        assert s_on.json()["active"] is True

        s_off = await client.post("/vision/screen/stop")
        assert s_off.status_code == 200
        assert s_off.json()["active"] is False

        g_cfg = await client.post("/vision/gesture/config", params={"enabled": True, "cursor_enabled": False})
        assert g_cfg.status_code == 200
        assert g_cfg.json()["enabled"] is True
        assert g_cfg.json()["cursor_enabled"] is False

        # Emergency stop disables gesture & screen session immediately
        app.state.engine.tools.emergency_stop.trigger("Test vision emergency stop")
        assert app.state.engine.gesture.enabled is False

        mems = await client.get("/vision/memories")
        assert mems.status_code == 200
        assert isinstance(mems.json(), list)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_qwen3_vl_visual_reasoning_and_unload(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    engine = JarvisEngine(settings)
    health = await engine.ollama.check_health()
    if not health.reachable:
        pytest.skip("Ollama not running locally")

    img_path = tmp_path / "ui_live.png"
    _render_ui_mockup(img_path)

    proc = psutil.Process(os.getpid())
    t0 = time.perf_counter()
    obs = await engine.vision.analyze_image(
        img_path,
        prompt="Analyze this UI screenshot and explain the error and what button is visible.",
        source=VisualSource.IMAGE_FILE,
        force_vlm=True,
    )
    vlm_latency_s = time.perf_counter() - t0
    rss_mb = proc.memory_info().rss / (1024 * 1024)

    print(
        f"\n[Phase 7 Live VLM Metrics] route={obs.route_used} model={obs.model_used} "
        f"latency={vlm_latency_s:.2f}s rss={rss_mb:.1f}MB summary={obs.summary[:120]!r}"
    )

    assert obs.route_used == "vlm"
    assert obs.model_used == "qwen3-vl:4b"
    assert len(obs.summary) > 10
    assert "error" in obs.summary.lower() or "connection" in obs.summary.lower() or "retry" in obs.summary.lower()

    # Unload Qwen3-VL:4b cleanly to preserve 16 GB unified memory
    unloaded = await engine.vision.unload_vision_model()
    assert unloaded is True
