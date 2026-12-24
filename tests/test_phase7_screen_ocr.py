"""Stage A tests for screen awareness, Apple Vision OCR, coordinate conversion, and privacy guards."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw, ImageFont

from jarvis.platform.adapters import MacOSPlatformAdapter
from jarvis.vision.models import CaptureMode
from jarvis.vision.ocr import AppleVisionOCR
from jarvis.vision.screen import ScreenObserver


def _render_text_png(path: Path, lines: list[str]) -> None:
    img = Image.new("RGB", (900, 320), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0), font=font)
        y += 80
    img.save(path, format="PNG")


def test_apple_vision_ocr_extracts_text_and_bboxes(tmp_path: Path) -> None:
    img_path = tmp_path / "ocr_sample.png"
    _render_text_png(img_path, ["Build Failed: ModuleNotFoundError", "Retry or Cancel"])

    ocr = AppleVisionOCR()
    res = ocr.recognize(img_path)
    assert res.backend == "apple-vision"
    assert res.elapsed_ms > 0
    assert len(res.blocks) >= 1
    assert "Build Failed" in res.full_text or "ModuleNotFoundError" in res.full_text
    assert res.mean_confidence > 0.3
    for b in res.blocks:
        nx, ny, nw, nh = b.bbox
        assert 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0


def test_screen_observer_sensitive_app_and_change_detection(tmp_path: Path) -> None:
    observer = ScreenObserver(
        scratch_dir=tmp_path / "scratch",
        excluded_apps=["1Password", "Keychain Access"],
        change_threshold=0.05,
        max_session_seconds=60.0,
    )

    assert observer.is_sensitive_target("1Password", "Vault") is not None
    assert observer.is_sensitive_target("Safari", "Login - Password Manager") is not None
    assert observer.is_sensitive_target("Visual Studio Code", "engine.py") is None

    # Bounded session lifecycle
    st = observer.start_session(CaptureMode.ACTIVE_WINDOW)
    assert st["active"] is True
    assert observer.is_session_active is True
    st_off = observer.stop_session()
    assert st_off["active"] is False

    # Lightweight frame diff change detection without LLM
    p1 = tmp_path / "f1.png"
    p2 = tmp_path / "f2.png"
    p3 = tmp_path / "f3.png"
    Image.new("RGB", (200, 200), (20, 20, 20)).save(p1)
    Image.new("RGB", (200, 200), (20, 20, 20)).save(p2)
    Image.new("RGB", (200, 200), (240, 240, 240)).save(p3)

    assert observer.has_meaningful_change(p1) is True
    assert observer.has_meaningful_change(p2) is False
    assert observer.has_meaningful_change(p3) is True


@pytest.mark.asyncio
async def test_screen_observer_permission_denial_and_coords(tmp_path: Path) -> None:
    # Coordinate mapping across multi-display / Retina offset
    sx, sy = MacOSPlatformAdapter.image_to_screen_coords(0.5, 0.25, (1440.0, 0.0, 1920.0, 1080.0))
    assert sx == 2400.0
    assert sy == 270.0

    observer = ScreenObserver(scratch_dir=tmp_path / "scratch", excluded_apps=["1Password"])
    with patch("jarvis.vision.screen.get_platform_adapter") as mock_get_adapter:
        adapter = mock_get_adapter.return_value
        adapter.supports_native_automation.return_value = True
        adapter.check_vision_permissions.return_value = {
            "screen_recording": False,
            "camera": False,
            "accessibility": False,
        }
        res = await observer.capture(CaptureMode.ACTIVE_WINDOW)
        assert res.success is False
        assert "permission" in (res.error or "").lower()
