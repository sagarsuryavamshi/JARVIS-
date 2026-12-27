"""Cross-Platform Local Camera Intelligence (AVFoundation/MediaFoundation/V4L2): disabled by default, immediate release."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from jarvis.platform import get_platform_adapter
from jarvis.platform.vision_backend import (
    check_camera_permission_status,
    enumerate_camera_devices,
    preferred_camera_cv_backends,
    resolve_preferred_camera,
)

logger = logging.getLogger("jarvis.vision.camera")


class CameraPermissionError(PermissionError):
    """Raised when camera access is blocked or denied by the operating system."""


class CameraUnavailableError(RuntimeError):
    """Raised when no camera or requested camera device is connected."""


class CameraBusyError(RuntimeError):
    """Raised when the requested camera is already held by another application."""


def assess_frame_quality(frame: np.ndarray) -> Dict[str, Any]:
    """Check whether a captured frame is too dark, washed out, or severely blurry without external calls."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return {"usable": False, "issue": "empty", "reason": "Captured frame was empty.", "brightness": 0.0, "blur_score": 0.0}
    arr = np.asarray(frame, dtype=np.float32)
    if arr.ndim == 3:
        gray = arr.mean(axis=2) / (255.0 if float(arr.max()) > 1.5 else 1.0)
    else:
        gray = arr / (255.0 if float(arr.max()) > 1.5 else 1.0)

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    # Fast discrete Laplacian variance approximation for sharpness
    if gray.shape[0] >= 4 and gray.shape[1] >= 4:
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * gray[1:-1, 1:-1]
        )
        blur_score = float(np.var(lap)) * 1000.0
    else:
        blur_score = 1.0

    if brightness < 0.04 and contrast < 0.02:
        return {
            "usable": False,
            "issue": "too_dark_or_covered",
            "reason": "The camera frame is nearly black or obstructed (lens covered or insufficient lighting).",
            "brightness": round(brightness, 3),
            "blur_score": round(blur_score, 3),
        }
    if brightness > 0.96 and contrast < 0.025:
        return {
            "usable": False,
            "issue": "overexposed",
            "reason": "The camera frame is overexposed / washed out.",
            "brightness": round(brightness, 3),
            "blur_score": round(blur_score, 3),
        }
    if blur_score < 0.05 and contrast > 0.03:
        return {
            "usable": True,
            "issue": "very_blurry",
            "reason": "The camera image appears noticeably blurry; fine details or small text may be unclear.",
            "brightness": round(brightness, 3),
            "blur_score": round(blur_score, 3),
        }
    return {
        "usable": True,
        "issue": "ok",
        "reason": "",
        "brightness": round(brightness, 3),
        "blur_score": round(blur_score, 3),
    }


_RESOLUTION_MAP: Dict[str, Tuple[int, int]] = {
    "480p": (640, 480),
    "720p": (1280, 720),
    "1080p": (1920, 1080),
}


class CameraManager:
    """Permission-gated cross-platform camera capture with immediate release on stop."""

    def __init__(
        self,
        *,
        scratch_dir: Path | str = "data/vision_tmp",
        default_device_index: int = 0,
        enabled: bool = False,
        auto_fallback: bool = False,
        resolution: str = "720p",
        init_timeout_seconds: float = 6.0,
    ) -> None:
        self.scratch_dir = Path(scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.device_index = default_device_index
        self.preferred_device: Optional[Union[int, str]] = default_device_index
        self.auto_fallback = auto_fallback
        self.resolution = resolution
        self.init_timeout_seconds = max(1.0, float(init_timeout_seconds))
        self._active = bool(enabled)
        self._cap = None
        self._cap_lock = threading.Lock()
        self.resolved_device_name: Optional[str] = None
        self.last_selection_notice: Optional[str] = None
        self._explicitly_pinned: bool = False

    @property
    def is_active(self) -> bool:
        return self._active

    def status(self) -> Dict[str, Any]:
        adapter = get_platform_adapter()
        perm = check_camera_permission_status(adapter.os_family)
        return {
            "active": self._active,
            "device_index": self.device_index,
            "device_name": self.resolved_device_name,
            "handle_open": self._cap is not None,
            "auto_fallback": self.auto_fallback,
            "resolution": self.resolution,
            "permission": perm,
            "notice": self.last_selection_notice,
        }

    def list_cameras(self, *, probe_opencv_fallback: bool = False) -> List[Dict[str, Any]]:
        """Enumerate local cameras cleanly without activating hardware on startup."""
        adapter = get_platform_adapter()
        return [
            d.to_dict()
            for d in enumerate_camera_devices(
                os_family=adapter.os_family,
                probe_opencv_fallback=probe_opencv_fallback,
            )
        ]

    def select_camera(self, index_or_id: Union[int, str]) -> int:
        if isinstance(index_or_id, int):
            if index_or_id < 0:
                raise ValueError("Camera index must be non-negative.")
            target_idx = index_or_id
        else:
            cameras = enumerate_camera_devices(os_family=get_platform_adapter().os_family)
            res = resolve_preferred_camera(cameras, preferred=index_or_id, auto_fallback=False)
            if res.camera is None:
                raise CameraUnavailableError(res.reason or f"Camera '{index_or_id}' is unavailable.")
            target_idx = res.camera.index

        was_active = self._active
        self.stop()
        self.device_index = target_idx
        self.preferred_device = index_or_id
        self._explicitly_pinned = True
        if was_active:
            self.start(target_idx)
        return self.device_index

    def _open_capture_device(self, cv2_mod: Any, target_index: int, os_family: str) -> Any:
        backend_names = preferred_camera_cv_backends(os_family)
        last_cap = None
        for bname in backend_names:
            backend_id = getattr(cv2_mod, bname, None)
            if backend_id is None:
                continue
            try:
                cap = cv2_mod.VideoCapture(target_index, backend_id)
                if cap is not None and cap.isOpened():
                    w, h = _RESOLUTION_MAP.get(self.resolution, (1280, 720))
                    try:
                        cap.set(cv2_mod.CAP_PROP_FRAME_WIDTH, float(w))
                        cap.set(cv2_mod.CAP_PROP_FRAME_HEIGHT, float(h))
                    except Exception:
                        pass
                    return cap
                if cap is not None:
                    cap.release()
                last_cap = cap
            except Exception as exc:
                logger.debug("Camera open failed on backend %s index %s: %s", bname, target_index, exc)
                if last_cap is not None:
                    try:
                        last_cap.release()
                    except Exception:
                        pass
        return None

    def start(self, device_index: Optional[Union[int, str]] = None) -> Dict[str, Any]:
        adapter = get_platform_adapter()
        os_family = adapter.os_family
        perm = check_camera_permission_status(os_family)
        if not perm.get("granted", True) and perm.get("status") == "denied":
            url = perm.get("settings_url")
            hint = f" Open privacy settings ({url}) to allow camera access." if url else ""
            raise CameraPermissionError(f"Camera permission is denied on this system.{hint}")
        if os_family == "macos":
            perms = adapter.check_vision_permissions()
            if adapter.supports_native_automation() and not perms.get("camera", True):
                raise CameraPermissionError(
                    "Camera permission is not granted in macOS System Settings > Privacy & Security."
                )

        if device_index is not None:
            if isinstance(device_index, int):
                self.device_index = device_index
                self.preferred_device = device_index
                self._explicitly_pinned = device_index != 0
            else:
                self.preferred_device = device_index
                self._explicitly_pinned = True

        self.last_selection_notice = None
        target_index = self.device_index
        discovered = enumerate_camera_devices(os_family=os_family)
        if discovered:
            pref = self.preferred_device if (self._explicitly_pinned or device_index is not None) else None
            sel = resolve_preferred_camera(
                discovered,
                preferred=pref,
                auto_fallback=self.auto_fallback,
            )
            if sel.camera is None:
                raise CameraUnavailableError(
                    sel.reason or "Selected camera is unavailable and automatic camera switching is disabled."
                )
            target_index = sel.camera.index
            self.device_index = target_index
            self.resolved_device_name = sel.camera.name
            if sel.requires_user_notice and sel.reason:
                self.last_selection_notice = sel.reason
        else:
            self.resolved_device_name = f"Camera {target_index}"

        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise CameraUnavailableError(f"OpenCV (cv2) is unavailable for camera capture: {exc}") from exc

        with self._cap_lock:
            if self._cap is not None and self._active:
                return self.status()
            t0 = time.monotonic()
            cap = self._open_capture_device(cv2, target_index, os_family)
            elapsed = time.monotonic() - t0
            if cap is None:
                raise CameraUnavailableError(
                    f"Unable to open camera device '{self.resolved_device_name or target_index}'. "
                    "It may be disconnected, unsupported, or in use by another app."
                )
            if elapsed > self.init_timeout_seconds:
                cap.release()
                raise CameraUnavailableError(
                    f"Camera initialization timed out after {elapsed:.1f}s."
                )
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
        """Read a single frame directly in memory and encode as JPEG for live preview."""
        if not self._active or self._cap is None:
            return None
        import cv2  # type: ignore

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
        """Capture a single frame from an active camera session with failure release."""
        if not self._active or self._cap is None:
            raise CameraUnavailableError("Camera is turned off. Explicitly enable the camera first.")

        import cv2  # type: ignore

        def _grab() -> Path:
            with self._cap_lock:
                if self._cap is None or not self._active:
                    raise CameraUnavailableError("Camera is turned off. Explicitly enable the camera first.")
                ok, frame = False, None
                for _ in range(2):
                    ok, frame = self._cap.read()
            if not ok or frame is None:
                # Release broken/disconnected stream handle rather than leaking it
                self.stop()
                raise CameraUnavailableError("Failed to read frame from camera (device may have disconnected).")
            out_path = self.scratch_dir / f"cam_{int(time.time() * 1000)}.jpg"
            cv2.imwrite(str(out_path), frame)
            return out_path

        return await asyncio.to_thread(_grab)
