"""macOS Screen Awareness: bounded capture, Retina/multi-display mapping, and sensitive-app exclusion."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from jarvis.platform import get_platform_adapter
from jarvis.vision.models import CaptureMode, ScreenCaptureResult

logger = logging.getLogger("jarvis.vision.screen")

_SENSITIVE_TITLE_KEYWORDS = (
    "password",
    "passkey",
    "secret",
    "private browsing",
    "incognito",
    "keychain",
    "1password",
    "bitwarden",
)


class ScreenObserver:
    """Manages local, permission-aware screen capture and lightweight change detection."""

    def __init__(
        self,
        *,
        scratch_dir: Path | str = "data/vision_tmp",
        excluded_apps: Optional[List[str]] = None,
        max_image_dim: int = 1280,
        change_threshold: float = 0.03,
        max_session_seconds: float = 120.0,
    ) -> None:
        self.scratch_dir = Path(scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)
        self.excluded_apps = [a.lower() for a in (excluded_apps or [])]
        self.max_image_dim = max_image_dim
        self.change_threshold = change_threshold
        self.max_session_seconds = max_session_seconds

        self._session_active = False
        self._session_started_at: float = 0.0
        self._session_mode: CaptureMode = CaptureMode.ACTIVE_WINDOW
        self._last_thumb: Optional[np.ndarray] = None
        self._last_capture: Optional[ScreenCaptureResult] = None

    @property
    def is_session_active(self) -> bool:
        if self._session_active and (time.monotonic() - self._session_started_at) > self.max_session_seconds:
            self.stop_session()
        return self._session_active

    def session_status(self) -> Dict[str, Any]:
        active = self.is_session_active
        remaining = (
            max(0.0, round(self.max_session_seconds - (time.monotonic() - self._session_started_at), 1))
            if active
            else 0.0
        )
        return {
            "active": active,
            "mode": self._session_mode.value,
            "remaining_seconds": remaining,
            "max_session_seconds": self.max_session_seconds,
        }

    def start_session(self, mode: CaptureMode = CaptureMode.ACTIVE_WINDOW) -> Dict[str, Any]:
        self._session_active = True
        self._session_started_at = time.monotonic()
        self._session_mode = mode
        self._last_thumb = None
        return self.session_status()

    def stop_session(self) -> Dict[str, Any]:
        self._session_active = False
        self._last_thumb = None
        return self.session_status()

    def is_sensitive_target(self, app_name: str, window_title: str = "") -> Optional[str]:
        app_low = app_name.lower().strip()
        title_low = window_title.lower().strip()
        for ex in self.excluded_apps:
            if ex and ex in app_low:
                return f"Blocked capture: sensitive application '{app_name}' is excluded."
        for kw in _SENSITIVE_TITLE_KEYWORDS:
            if kw in title_low:
                return f"Blocked capture: sensitive window title detected ('{kw}')."
        return None

    def _downscale_and_save(self, src_path: Path) -> Tuple[int, int]:
        with Image.open(src_path) as img:
            w, h = img.size
            if max(w, h) > self.max_image_dim:
                ratio = self.max_image_dim / float(max(w, h))
                new_size = (max(1, int(round(w * ratio))), max(1, int(round(h * ratio))))
                resized = img.resize(new_size, Image.Resampling.LANCZOS)
                resized.save(src_path, format="PNG")
                return new_size
            return (w, h)

    def has_meaningful_change(self, image_path: Path) -> bool:
        """Detect meaningful screen changes via 64x64 grayscale L1 diff without invoking any LLM."""
        try:
            with Image.open(image_path) as img:
                gray = img.convert("L").resize((64, 64), Image.Resampling.BILINEAR)
                arr = np.asarray(gray, dtype=np.float32) / 255.0
        except Exception:
            return True

        if self._last_thumb is None:
            self._last_thumb = arr
            return True

        diff = float(np.mean(np.abs(arr - self._last_thumb)))
        if diff >= self.change_threshold:
            self._last_thumb = arr
            return True
        return False

    async def capture(
        self,
        mode: CaptureMode = CaptureMode.ACTIVE_WINDOW,
        *,
        window_id: Optional[int] = None,
        display_index: int = 0,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> ScreenCaptureResult:
        """Capture screen, active/selected window, or region locally on macOS."""
        adapter = get_platform_adapter()
        perms = adapter.check_vision_permissions()
        had_preflight = bool(perms.get("screen_recording", True))
        if adapter.supports_native_automation() and not had_preflight:
            try:
                import Quartz

                if hasattr(Quartz, "CGRequestScreenCaptureAccess"):
                    Quartz.CGRequestScreenCaptureAccess()
            except Exception:
                pass

        fg = adapter.get_foreground_window()
        app_name = str((fg or {}).get("app_name", ""))
        window_title = str((fg or {}).get("window_title", ""))
        displays = adapter.get_displays()
        scale_factor = float(displays[0].get("scale_factor", 1.0)) if displays else 1.0

        target_win = fg
        if mode == CaptureMode.SELECTED_WINDOW and window_id is not None:
            for w in adapter.list_windows():
                if w.get("window_id") == window_id:
                    target_win = w
                    app_name = str(w.get("app_name", ""))
                    window_title = str(w.get("window_title", ""))
                    break

        blocked = self.is_sensitive_target(app_name, window_title)
        if blocked:
            return ScreenCaptureResult(
                success=False,
                mode=mode,
                app_name=app_name,
                window_title=window_title,
                blocked_reason=blocked,
                error=blocked,
            )

        out_path = self.scratch_dir / f"screen_{int(time.time() * 1000)}.png"
        cmd = ["screencapture", "-x"]
        bounds: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        used_win_id: Optional[int] = None
        used_disp_id: Optional[int] = None

        is_self_window = app_name.strip().lower() in (
            "j.a.r.v.i.s.",
            "jarvis",
            "jarvis-desktop",
        )
        if mode == CaptureMode.REGION and region is not None:
            rx, ry, rw, rh = region
            cmd.extend(["-R", f"{rx},{ry},{rw},{rh}"])
            bounds = (float(rx), float(ry), float(rw), float(rh))
        elif (
            mode in (CaptureMode.ACTIVE_WINDOW, CaptureMode.SELECTED_WINDOW)
            and target_win
            and int(target_win.get("window_id", 0)) > 0
            and not (mode == CaptureMode.ACTIVE_WINDOW and is_self_window)
        ):
            used_win_id = int(target_win["window_id"])
            cmd.extend(["-l", str(used_win_id)])
            bounds = (
                float(target_win.get("x", 0.0)),
                float(target_win.get("y", 0.0)),
                float(target_win.get("width", 0.0)),
                float(target_win.get("height", 0.0)),
            )
        else:
            if displays and 0 <= display_index < len(displays):
                d = displays[display_index]
                used_disp_id = int(d["display_id"])
                scale_factor = float(d.get("scale_factor", 1.0))
                bounds = (float(d["x"]), float(d["y"]), float(d["width"]), float(d["height"]))
                cmd.extend(["-D", str(display_index + 1)])

        cmd.append(str(out_path))
        proc = await asyncio.to_thread(
            subprocess.run,
            cmd,
            capture_output=True,
            text=True,
            timeout=20,
        )
        if (proc.returncode != 0 or not out_path.is_file()) and used_win_id is not None:
            # Fallback to full display if window-specific capture failed
            proc = await asyncio.to_thread(
                subprocess.run,
                ["screencapture", "-x", str(out_path)],
                capture_output=True,
                text=True,
                timeout=20,
            )
        if proc.returncode != 0 or not out_path.is_file():
            raw_err = (proc.stderr or proc.stdout or "").strip()
            if not had_preflight:
                err_msg = (
                    "Screen Recording permission is not active for this J.A.R.V.I.S. build. "
                    "In macOS System Settings > Privacy & Security > Screen & System Audio Recording, "
                    "toggle J.A.R.V.I.S. OFF and back ON (or re-add it), then retry."
                )
            else:
                err_msg = raw_err or "Screen capture failed or permission denied."
            return ScreenCaptureResult(
                success=False,
                mode=mode,
                app_name=app_name,
                window_title=window_title,
                error=err_msg,
            )

        w, h = self._downscale_and_save(out_path)
        res = ScreenCaptureResult(
            success=True,
            mode=mode,
            image_path=str(out_path),
            width=w,
            height=h,
            scale_factor=scale_factor,
            bounds=bounds,
            display_id=used_disp_id,
            window_id=used_win_id,
            app_name=app_name,
            window_title=window_title,
        )
        self._last_capture = res
        return res
