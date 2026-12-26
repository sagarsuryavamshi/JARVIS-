"""Local Camera Intelligence (AVFoundation/OpenCV): disabled by default, immediate resource release, no facial ID."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from jarvis.platform import get_platform_adapter

logger = logging.getLogger("jarvis.vision.camera")


class CameraManager:
    """Permission-gated local camera capture with immediate release on stop."""

    def __init__(
        self,
        *,
        scratch_dir: Path | str = "data/vision_tmp",
        default_device_index: int = 0,
        enabled: bool = False,
    ) -> None:
        self.scratch_dir = Path(scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.device_index = default_device_index
        self._active = bool(enabled)
        self._cap = None
        self._cap_lock = threading.Lock()

    @property
    def is_active(self) -> bool:
        return self._active

    def status(self) -> Dict[str, Any]:
        return {
            "active": self._active,
            "device_index": self.device_index,
            "handle_open": self._cap is not None,
        }

    def list_cameras(self) -> List[Dict[str, Any]]:
        """List available local cameras via AVFoundation (or probe OpenCV indices)."""
        devices: List[Dict[str, Any]] = []
        try:
            import AVFoundation

            av_devices = AVFoundation.AVCaptureDevice.devicesWithMediaType_(
                AVFoundation.AVMediaTypeVideo
            ) or []
            for idx, dev in enumerate(av_devices):
                devices.append(
                    {
                        "index": idx,
                        "name": str(dev.localizedName()),
                        "unique_id": str(dev.uniqueID()),
                    }
                )
            if devices:
                return devices
        except Exception:
            pass

        try:
            import cv2

            for idx in range(3):
                cap = cv2.VideoCapture(idx)
                if cap is not None and cap.isOpened():
                    devices.append({"index": idx, "name": f"Camera {idx}", "unique_id": str(idx)})
                    cap.release()
        except Exception:
            pass
        return devices

    def select_camera(self, index: int) -> int:
        if index < 0:
            raise ValueError("Camera index must be non-negative.")
        was_active = self._active
        self.stop()
        self.device_index = index
        if was_active:
            self.start(index)
        return self.device_index

    def start(self, device_index: Optional[int] = None) -> Dict[str, Any]:
        adapter = get_platform_adapter()
        perms = adapter.check_vision_permissions()
        if adapter.supports_native_automation() and not perms.get("camera", True):
            raise PermissionError(
                "Camera permission is not granted in macOS System Settings > Privacy & Security."
            )

        if device_index is not None:
            self.device_index = device_index

        import cv2

        backend = getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY)
        cap = cv2.VideoCapture(self.device_index, backend)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            raise RuntimeError(f"Unable to open camera device index {self.device_index}.")
        self._cap = cap
        self._active = True
        return self.status()

    def stop(self) -> Dict[str, Any]:
        """Immediately release camera hardware handle and mark session inactive."""
        with self._cap_lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._active = False
        return self.status()

    def read_jpeg_bytes(self, max_width: int = 840, quality: int = 75) -> Optional[bytes]:
        """Read a single frame directly in memory and encode as JPEG for smooth live preview."""
        if not self._active or self._cap is None:
            return None
        import cv2

        with self._cap_lock:
            if not self._active or self._cap is None:
                return None
            ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        h, w = frame.shape[:2]
        if w > max_width and max_width > 0:
            scale = max_width / float(w)
            frame = cv2.resize(
                frame,
                (max_width, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok_enc:
            return None
        return buf.tobytes()

    async def capture_frame(self, keep_temp: bool = False) -> Path:
        """Capture a single frame from an active camera session."""
        if not self._active or self._cap is None:
            raise RuntimeError("Camera is turned off. Explicitly enable the camera first.")

        import cv2

        def _grab() -> Path:
            with self._cap_lock:
                if self._cap is None or not self._active:
                    raise RuntimeError("Camera is turned off. Explicitly enable the camera first.")
                ok, frame = False, None
                for _ in range(2):
                    ok, frame = self._cap.read()
            if not ok or frame is None:
                raise RuntimeError("Failed to read frame from camera.")
            out_path = self.scratch_dir / f"cam_{int(time.time() * 1000)}.jpg"
            cv2.imwrite(str(out_path), frame)
            return out_path

        return await asyncio.to_thread(_grab)
