"""Stage C tests for CameraManager lifecycle, permission denial, selection, and immediate release."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from jarvis.vision.camera import CameraManager


def test_camera_disabled_by_default_and_releases_on_stop(tmp_path: Path) -> None:
    cam = CameraManager(scratch_dir=tmp_path / "cam", default_device_index=0, enabled=False)
    assert cam.is_active is False
    assert cam.status()["handle_open"] is False

    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.read.return_value = (True, np.zeros((240, 320, 3), dtype=np.uint8))

    with patch("jarvis.vision.camera.get_platform_adapter") as mock_adapter, patch(
        "cv2.VideoCapture", return_value=fake_cap
    ):
        mock_adapter.return_value.supports_native_automation.return_value = True
        mock_adapter.return_value.check_vision_permissions.return_value = {"camera": True}

        st = cam.start(0)
        assert st["active"] is True
        assert st["handle_open"] is True

        off = cam.stop()
        assert off["active"] is False
        assert off["handle_open"] is False
        fake_cap.release.assert_called_once()


@pytest.mark.asyncio
async def test_camera_permission_denial_and_frame_capture(tmp_path: Path) -> None:
    cam = CameraManager(scratch_dir=tmp_path / "cam", enabled=False)

    # Capture fails when camera is off
    with pytest.raises(RuntimeError):
        await cam.capture_frame()

    # Permission denial raises PermissionError
    with patch("jarvis.vision.camera.get_platform_adapter") as mock_adapter:
        mock_adapter.return_value.supports_native_automation.return_value = True
        mock_adapter.return_value.check_vision_permissions.return_value = {"camera": False}
        with pytest.raises(PermissionError):
            cam.start(0)

    # Successful frame capture + release
    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.read.return_value = (True, np.full((240, 320, 3), 128, dtype=np.uint8))

    with patch("jarvis.vision.camera.get_platform_adapter") as mock_adapter, patch(
        "cv2.VideoCapture", return_value=fake_cap
    ):
        mock_adapter.return_value.supports_native_automation.return_value = True
        mock_adapter.return_value.check_vision_permissions.return_value = {"camera": True}
        cam.start(0)
        frame_path = await cam.capture_frame()
        assert frame_path.is_file()
        cam.stop()
        assert cam.is_active is False


@pytest.mark.asyncio
async def test_camera_control_capture_saves_to_authorized_path(tmp_path: Path) -> None:
    from jarvis.config import Settings
    from jarvis.core.engine import JarvisEngine

    settings = Settings(
        memory_db_path=str(tmp_path / "mem.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        speaker_profile_path=str(tmp_path / "speaker.json"),
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
    )
    engine = JarvisEngine(settings)
    engine.tools.authorized_roots.append(tmp_path)

    fake_cap = MagicMock()
    fake_cap.isOpened.return_value = True
    fake_cap.read.return_value = (True, np.full((240, 320, 3), 180, dtype=np.uint8))

    out_file = tmp_path / "saved_snapshot.jpg"
    with patch("jarvis.vision.camera.get_platform_adapter") as mock_adapter, patch(
        "cv2.VideoCapture", return_value=fake_cap
    ):
        mock_adapter.return_value.supports_native_automation.return_value = True
        mock_adapter.return_value.check_vision_permissions.return_value = {"camera": True}

        res_start = await engine.tools.execute("camera_control", {"action": "start"})
        assert res_start.success is True

        res_cap = await engine.tools.execute(
            "camera_control",
            {"action": "capture", "save_path": str(out_file)},
        )
        assert res_cap.success is True
        assert out_file.is_file()
        assert res_cap.data["saved_path"] == str(out_file.resolve())

        res_stop = await engine.tools.execute("camera_control", {"action": "stop"})
        assert res_stop.success is True
        assert engine.camera.is_active is False
