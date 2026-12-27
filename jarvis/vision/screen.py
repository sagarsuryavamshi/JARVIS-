"""Cross-Platform Screen Awareness: bounded capture, multi-display/DPI mapping, and scope-preserving privacy controls."""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from jarvis.platform import get_platform_adapter
from jarvis.platform.vision_backend import check_screen_permission_status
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
    "credential",
)


class ScreenObserver:
    """Manages local, permission-aware screen capture across macOS, Windows, and Linux."""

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

    def cleanup_scratch(self, *, max_age_seconds: float = 300.0) -> int:
        """Delete stale temporary vision files cleanly."""
        removed = 0
        now = time.time()
        if not self.scratch_dir.is_dir():
            return 0
        for item in self.scratch_dir.iterdir():
            if not item.is_file():
                continue
            try:
                if (now - item.stat().st_mtime) >= max_age_seconds:
                    item.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
        return removed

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

    def _resolve_target_window(
        self,
        adapter: Any,
        mode: CaptureMode,
        window_id: Optional[int],
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        if mode == CaptureMode.SELECTED_WINDOW:
            if window_id is None:
                return None, "Please specify which window should be captured."
            for w in adapter.list_windows():
                if int(w.get("window_id", 0)) == int(window_id):
                    return w, None
            return None, f"Requested window ({window_id}) is no longer visible (preserving scope; not capturing desktop)."
        if mode == CaptureMode.ACTIVE_WINDOW:
            fg = adapter.get_foreground_window()
            return fg, None
        return None, None

    async def capture(
        self,
        mode: CaptureMode = CaptureMode.ACTIVE_WINDOW,
        *,
        window_id: Optional[int] = None,
        display_index: int = 0,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> ScreenCaptureResult:
        """Capture screen, active/selected window, display, or region locally on macOS, Windows, or Linux."""
        adapter = get_platform_adapter()
        os_family = adapter.os_family

        if os_family == "macos":
            perms = adapter.check_vision_permissions()
            had_preflight = bool(perms.get("screen_recording", True))
            if adapter.supports_native_automation() and not had_preflight:
                try:
                    import Quartz

                    if hasattr(Quartz, "CGRequestScreenCaptureAccess"):
                        Quartz.CGRequestScreenCaptureAccess()
                except Exception:
                    pass
        else:
            had_preflight = bool(check_screen_permission_status(os_family).get("granted", True))

        target_win, win_err = self._resolve_target_window(adapter, mode, window_id)
        if win_err is not None:
            return ScreenCaptureResult(success=False, mode=mode, error=win_err)

        app_name = str((target_win or {}).get("app_name", ""))
        window_title = str((target_win or {}).get("window_title", ""))
        displays = adapter.get_displays()
        scale_factor = float(displays[0].get("scale_factor", 1.0)) if displays else 1.0
        if displays and 0 <= display_index < len(displays):
            scale_factor = float(displays[display_index].get("scale_factor", 1.0))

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

        if os_family == "windows":
            return await self._capture_windows(
                out_path,
                mode=mode,
                target_win=target_win,
                window_id=window_id,
                display_index=display_index,
                displays=displays,
                region=region,
                app_name=app_name,
                window_title=window_title,
                scale_factor=scale_factor,
            )
        if os_family == "linux":
            return await self._capture_linux(
                out_path,
                mode=mode,
                region=region,
                app_name=app_name,
                window_title=window_title,
                scale_factor=scale_factor,
            )
        return await self._capture_macos(
            out_path,
            mode=mode,
            target_win=target_win,
            displays=displays,
            display_index=display_index,
            region=region,
            app_name=app_name,
            window_title=window_title,
            scale_factor=scale_factor,
            had_preflight=had_preflight,
        )

    async def _capture_macos(
        self,
        out_path: Path,
        *,
        mode: CaptureMode,
        target_win: Optional[Dict[str, Any]],
        displays: List[Dict[str, Any]],
        display_index: int,
        region: Optional[Tuple[int, int, int, int]],
        app_name: str,
        window_title: str,
        scale_factor: float,
        had_preflight: bool,
    ) -> ScreenCaptureResult:
        cmd = ["screencapture", "-x"]
        bounds: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        used_win_id: Optional[int] = None
        used_disp_id: Optional[int] = None

        is_self_window = app_name.strip().lower() in ("j.a.r.v.i.s.", "jarvis", "jarvis-desktop")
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
            if mode == CaptureMode.SELECTED_WINDOW:
                return ScreenCaptureResult(
                    success=False,
                    mode=mode,
                    app_name=app_name,
                    window_title=window_title,
                    error="Unable to resolve selected window handle; not falling back to full desktop.",
                )
            if displays and 0 <= display_index < len(displays):
                d = displays[display_index]
                used_disp_id = int(d["display_id"])
                scale_factor = float(d.get("scale_factor", 1.0))
                bounds = (float(d["x"]), float(d["y"]), float(d["width"]), float(d["height"]))
                cmd.extend(["-D", str(display_index + 1)])

        cmd.append(str(out_path))
        proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=20)
        if (proc.returncode != 0 or not out_path.is_file()) and used_win_id is not None:
            # Preserve scope on explicit SELECTED_WINDOW; allow display fallback only for ACTIVE_WINDOW
            if mode == CaptureMode.SELECTED_WINDOW:
                return ScreenCaptureResult(
                    success=False,
                    mode=mode,
                    app_name=app_name,
                    window_title=window_title,
                    error=f"Window capture failed for '{app_name or used_win_id}'; preserving scope without full desktop fallback.",
                )
            proc = await asyncio.to_thread(
                subprocess.run, ["screencapture", "-x", str(out_path)], capture_output=True, text=True, timeout=20
            )

        if proc.returncode != 0 or not out_path.is_file():
            raw_err = (proc.stderr or proc.stdout or "").strip()
            err_msg = (
                (
                    "Screen Recording permission is not active for this J.A.R.V.I.S. build. "
                    "In macOS System Settings > Privacy & Security > Screen & System Audio Recording, "
                    "toggle J.A.R.V.I.S. OFF and back ON (or re-add it), then retry."
                )
                if not had_preflight
                else (raw_err or "Screen capture failed or permission denied.")
            )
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

    async def _capture_windows(
        self,
        out_path: Path,
        *,
        mode: CaptureMode,
        target_win: Optional[Dict[str, Any]],
        window_id: Optional[int],
        display_index: int,
        displays: List[Dict[str, Any]],
        region: Optional[Tuple[int, int, int, int]],
        app_name: str,
        window_title: str,
        scale_factor: float,
    ) -> ScreenCaptureResult:
        from jarvis.platform.windows_system import get_windows_system_controller

        win_mode: Any = "primary"
        used_win_id = window_id or (int(target_win["window_id"]) if target_win and target_win.get("window_id") else None)
        used_disp_id = (
            int(displays[display_index]["display_id"])
            if displays and 0 <= display_index < len(displays)
            else None
        )

        if mode == CaptureMode.REGION:
            win_mode = "region"
        elif mode == CaptureMode.SELECTED_WINDOW:
            win_mode = "selected_window"
        elif mode == CaptureMode.ACTIVE_WINDOW:
            win_mode = "active_window"
        elif mode == CaptureMode.FULL_DISPLAY:
            win_mode = "display" if displays else "full_desktop"

        ctrl = get_windows_system_controller()
        ok, msg, data = await asyncio.to_thread(
            ctrl.backend.capture_screenshot,
            out_path,
            mode=win_mode,
            display_index=display_index,
            window_id=used_win_id,
            region=region,
        )
        if not ok or not out_path.is_file():
            return ScreenCaptureResult(
                success=False,
                mode=mode,
                app_name=app_name,
                window_title=window_title,
                error=msg or "Windows screen capture failed.",
            )

        w, h = self._downscale_and_save(out_path)
        bounds_raw = data.get("bounds") or (0.0, 0.0, float(w), float(h))
        res = ScreenCaptureResult(
            success=True,
            mode=mode,
            image_path=str(out_path),
            width=w,
            height=h,
            scale_factor=scale_factor,
            bounds=(float(bounds_raw[0]), float(bounds_raw[1]), float(bounds_raw[2]), float(bounds_raw[3])),
            display_id=used_disp_id,
            window_id=data.get("window_id") or used_win_id,
            app_name=app_name,
            window_title=window_title,
        )
        self._last_capture = res
        return res

    async def _capture_linux(
        self,
        out_path: Path,
        *,
        mode: CaptureMode,
        region: Optional[Tuple[int, int, int, int]],
        app_name: str,
        window_title: str,
        scale_factor: float,
    ) -> ScreenCaptureResult:
        if mode == CaptureMode.SELECTED_WINDOW:
            return ScreenCaptureResult(
                success=False,
                mode=mode,
                error="Window-targeted capture on Linux requires display-server window selection; use full display or region.",
            )
        grim = shutil.which("grim")
        scrot = shutil.which("scrot")
        if grim:
            cmd = [grim]
            if mode == CaptureMode.REGION and region is not None:
                rx, ry, rw, rh = region
                cmd.extend(["-g", f"{rx},{ry} {rw}x{rh}"])
            cmd.append(str(out_path))
            proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=15)
            if proc.returncode != 0 or not out_path.is_file():
                return ScreenCaptureResult(success=False, mode=mode, error=proc.stderr.strip() or "Linux `grim` capture failed.")
        elif scrot:
            cmd = [scrot]
            if mode == CaptureMode.ACTIVE_WINDOW:
                cmd.append("-u")
            cmd.append(str(out_path))
            proc = await asyncio.to_thread(subprocess.run, cmd, capture_output=True, text=True, timeout=15)
            if proc.returncode != 0 or not out_path.is_file():
                return ScreenCaptureResult(success=False, mode=mode, error=proc.stderr.strip() or "Linux `scrot` capture failed.")
        else:
            return ScreenCaptureResult(
                success=False,
                mode=mode,
                app_name=app_name,
                window_title=window_title,
                error="Linux screen capture requires `grim` (Wayland) or `scrot` (X11) installed.",
            )

        w, h = self._downscale_and_save(out_path)
        res = ScreenCaptureResult(
            success=True,
            mode=mode,
            image_path=str(out_path),
            width=w,
            height=h,
            scale_factor=scale_factor,
            bounds=(0.0, 0.0, float(w), float(h)),
            app_name=app_name,
            window_title=window_title,
        )
        self._last_capture = res
        return res
