"""Platform adapter interface isolating OS-specific automation for macOS, Windows, and Linux."""

from __future__ import annotations

import os
import platform
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple, runtime_checkable


@runtime_checkable
class PlatformAdapter(Protocol):
    """OS-independent contract for desktop automation adapters."""

    os_name: str

    def is_shift_pressed(self) -> bool:
        """Return True if either Shift modifier key is currently held."""
        ...

    def supports_native_automation(self) -> bool:
        """Return True if native OS automation is implemented on this platform."""
        ...

    def check_vision_permissions(self) -> Dict[str, bool]:
        """Return local OS permission status for screen_recording, camera, and accessibility."""
        ...

    def get_displays(self) -> List[Dict[str, Any]]:
        """Return connected display descriptors with bounds and Retina scale factor."""
        ...

    def get_foreground_window(self) -> Optional[Dict[str, Any]]:
        """Return metadata for the active foreground window."""
        ...

    def list_windows(self) -> List[Dict[str, Any]]:
        """Return visible on-screen windows."""
        ...

    def save_text_with_dialog(self, suggested_filename: str, content: str) -> Optional[str]:
        """Prompt user with a native OS save dialog and write text content cleanly."""
        ...


class MacOSPlatformAdapter:
    """macOS implementation backed by Quartz, Vision, AVFoundation, and AppleScript."""

    os_name = "Darwin"

    def is_shift_pressed(self) -> bool:
        try:
            import Quartz

            flags = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateCombinedSessionState)
            return bool(flags & Quartz.kCGEventFlagMaskShift)
        except Exception:
            return False

    def supports_native_automation(self) -> bool:
        return True

    def check_vision_permissions(self) -> Dict[str, bool]:
        perms = {"screen_recording": False, "camera": False, "accessibility": False}
        try:
            import Quartz

            if hasattr(Quartz, "CGPreflightScreenCaptureAccess"):
                perms["screen_recording"] = bool(Quartz.CGPreflightScreenCaptureAccess())
        except Exception:
            pass
        try:
            import AVFoundation

            status = int(
                AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(
                    AVFoundation.AVMediaTypeVideo
                )
            )
            perms["camera"] = status == 3
        except Exception:
            pass
        try:
            import Quartz

            if hasattr(Quartz, "AXIsProcessTrusted"):
                perms["accessibility"] = bool(Quartz.AXIsProcessTrusted())
        except Exception:
            pass
        return perms

    def check_all_permissions(self) -> Dict[str, Dict[str, Any]]:
        """Inspect relevant macOS privacy permissions accurately without triggering unwanted prompts."""
        def _av_status(media_type_name: str) -> str:
            try:
                import AVFoundation

                media_type = getattr(AVFoundation, media_type_name)
                code = int(AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(media_type))
                return {0: "not_requested", 1: "restricted", 2: "denied", 3: "granted"}.get(code, "unknown")
            except Exception:
                return "unknown"

        mic_st = _av_status("AVMediaTypeAudio")
        cam_st = _av_status("AVMediaTypeVideo")

        screen_st = "unknown"
        try:
            import Quartz

            if hasattr(Quartz, "CGPreflightScreenCaptureAccess"):
                screen_st = "granted" if Quartz.CGPreflightScreenCaptureAccess() else "not_requested"
        except Exception:
            pass

        ax_st = "unknown"
        try:
            import Quartz

            if hasattr(Quartz, "AXIsProcessTrusted"):
                ax_st = "granted" if Quartz.AXIsProcessTrusted() else "not_requested"
        except Exception:
            pass

        bt_st = "unknown"
        try:
            import CoreBluetooth  # type: ignore

            auth_fn = getattr(CoreBluetooth.CBManager, "authorization", None)
            if auth_fn is not None:
                code = int(auth_fn())
                bt_st = {0: "not_requested", 1: "restricted", 2: "denied", 3: "granted"}.get(code, "unknown")
        except Exception:
            bt_st = "unknown"

        files_st = "granted"
        try:
            from jarvis.platform.paths import resolve_app_paths

            d = resolve_app_paths().data_dir
            d.mkdir(parents=True, exist_ok=True)
        except Exception:
            files_st = "denied"

        def _dir_perm_status(target_dir: Path) -> str:
            try:
                if not target_dir.exists():
                    return "not_requested"
                return "granted" if os.access(target_dir, os.R_OK) else "denied"
            except Exception:
                return "unknown"

        downloads_st = _dir_perm_status(Path.home() / "Downloads")
        documents_st = _dir_perm_status(Path.home() / "Documents")
        chrome_installed = Path("/Applications/Google Chrome.app").exists()

        return {
            "microphone": {
                "label": "Microphone",
                "status": mic_st,
                "granted": mic_st == "granted",
                "reason": "Required for wake-word detection, voice commands, and speaker verification.",
            },
            "camera": {
                "label": "Camera",
                "status": cam_st,
                "granted": cam_st == "granted",
                "reason": "Required only when you request camera snapshots or visual analysis.",
            },
            "screen_recording": {
                "label": "Screen Recording",
                "status": screen_st,
                "granted": screen_st == "granted",
                "reason": "Required when asking JARVIS to read or analyze your screen.",
            },
            "accessibility": {
                "label": "Accessibility",
                "status": ax_st,
                "granted": ax_st == "granted",
                "reason": "Used for authorized Shift-interrupt key monitoring and UI automation.",
            },
            "automation": {
                "label": "Automation (Apple Events)",
                "status": "unknown",
                "granted": False,
                "reason": "Requested on demand by macOS when reading permitted Chrome tab metadata or automating apps like Spotify.",
            },
            "personal_chrome": {
                "label": "Personal Google Chrome",
                "status": "granted" if chrome_installed else "not_requested",
                "granted": chrome_installed,
                "reason": "Optional opt-in for YouTube playback & permitted active tab metadata discovery.",
            },
            "downloads_dir": {
                "label": "Downloads Folder",
                "status": downloads_st,
                "granted": downloads_st == "granted",
                "reason": "On-demand discovery and reading of completed browser downloads in ~/Downloads.",
            },
            "documents_dir": {
                "label": "Documents Folder",
                "status": documents_st,
                "granted": documents_st == "granted",
                "reason": "Stores explicitly saved research reports in ~/Documents/JARVIS/Research.",
            },
            "notifications": {
                "label": "Notifications",
                "status": "unknown",
                "granted": True,
                "reason": "Delivers completed timer alerts and critical task/connection notices.",
            },
            "bluetooth": {
                "label": "Bluetooth",
                "status": bt_st,
                "granted": bt_st == "granted",
                "reason": "Optional — used only when inspecting or toggling Bluetooth power.",
            },
            "files": {
                "label": "Files & Folders",
                "status": files_st,
                "granted": files_st == "granted",
                "reason": "Stores local memories, chats, preferences, and user-approved file attachments.",
            },
        }

    def get_displays(self) -> List[Dict[str, Any]]:
        displays: List[Dict[str, Any]] = []
        try:
            import Quartz

            err, ids, count = Quartz.CGGetActiveDisplayList(16, None, None)
            if err == 0 and ids:
                main_id = Quartz.CGMainDisplayID()
                for did in ids[:count]:
                    bounds = Quartz.CGDisplayBounds(did)
                    mode = Quartz.CGDisplayCopyDisplayMode(did)
                    pixel_w = Quartz.CGDisplayModeGetPixelWidth(mode) if mode else int(bounds.size.width)
                    scale = round(pixel_w / max(1.0, float(bounds.size.width)), 2)
                    displays.append(
                        {
                            "display_id": int(did),
                            "x": float(bounds.origin.x),
                            "y": float(bounds.origin.y),
                            "width": float(bounds.size.width),
                            "height": float(bounds.size.height),
                            "scale_factor": max(1.0, scale),
                            "is_main": int(did) == int(main_id),
                        }
                    )
        except Exception:
            pass
        return displays

    def get_foreground_window(self) -> Optional[Dict[str, Any]]:
        try:
            from AppKit import NSWorkspace

            active = NSWorkspace.sharedWorkspace().frontmostApplication()
            if not active:
                return None
            pid = int(active.processIdentifier())
            app_name = str(active.localizedName() or "")
            bundle_id = str(active.bundleIdentifier() or "")
            for win in self.list_windows():
                if win.get("owner_pid") == pid:
                    return win
            return {
                "window_id": 0,
                "owner_pid": pid,
                "app_name": app_name,
                "bundle_id": bundle_id,
                "window_title": "",
                "x": 0.0,
                "y": 0.0,
                "width": 0.0,
                "height": 0.0,
            }
        except Exception:
            return None

    def list_windows(self) -> List[Dict[str, Any]]:
        windows: List[Dict[str, Any]] = []
        try:
            import Quartz

            opts = (
                Quartz.kCGWindowListOptionOnScreenOnly
                | Quartz.kCGWindowListExcludeDesktopElements
            )
            info_list = Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []
            for w in info_list:
                if int(w.get("kCGWindowLayer", 0)) != 0:
                    continue
                b = w.get("kCGWindowBounds") or {}
                width = float(b.get("Width", 0.0))
                height = float(b.get("Height", 0.0))
                if width < 50 or height < 50:
                    continue
                windows.append(
                    {
                        "window_id": int(w.get("kCGWindowNumber", 0)),
                        "owner_pid": int(w.get("kCGWindowOwnerPID", 0)),
                        "app_name": str(w.get("kCGWindowOwnerName", "")),
                        "bundle_id": "",
                        "window_title": str(w.get("kCGWindowName", "")),
                        "x": float(b.get("X", 0.0)),
                        "y": float(b.get("Y", 0.0)),
                        "width": width,
                        "height": height,
                    }
                )
        except Exception:
            pass
        return windows

    @staticmethod
    def save_text_with_dialog(suggested_filename: str, content: str) -> Optional[str]:
        """Open native macOS NSSavePanel via osascript and write text to the chosen path."""
        import re
        import subprocess
        from pathlib import Path

        safe_default = re.sub(r"[^a-zA-Z0-9._-]+", "_", suggested_filename).strip("_") or "snippet.txt"
        script = (
            f'set chosenFile to choose file name with prompt "Save file as" default name "{safe_default}"\n'
            'return POSIX path of chosenFile'
        )
        proc = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return None
        chosen = proc.stdout.strip()
        if not chosen:
            return None
        dest = Path(chosen)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        return str(dest)

    @staticmethod
    def image_to_screen_coords(
        norm_x: float,
        norm_y: float,
        capture_bounds: Tuple[float, float, float, float],
    ) -> Tuple[float, float]:
        """Convert normalized [0..1] image coordinates into logical macOS screen points."""
        bx, by, bw, bh = capture_bounds
        sx = bx + max(0.0, min(1.0, norm_x)) * bw
        sy = by + max(0.0, min(1.0, norm_y)) * bh
        return (round(sx, 1), round(sy, 1))


class FuturePlatformAdapter:
    """Placeholder adapter for future Windows/Linux implementations."""

    def __init__(self, os_name: str) -> None:
        self.os_name = os_name

    def is_shift_pressed(self) -> bool:
        return False

    def supports_native_automation(self) -> bool:
        return False

    def check_vision_permissions(self) -> Dict[str, bool]:
        return {"screen_recording": False, "camera": False, "accessibility": False}

    def check_all_permissions(self) -> Dict[str, Dict[str, Any]]:
        return {}

    def get_displays(self) -> List[Dict[str, Any]]:
        return []

    def get_foreground_window(self) -> Optional[Dict[str, Any]]:
        return None

    def list_windows(self) -> List[Dict[str, Any]]:
        return []

    def save_text_with_dialog(self, suggested_filename: str, content: str) -> Optional[str]:
        return None


def get_platform_adapter() -> PlatformAdapter:
    """Return the active OS platform adapter."""
    system = platform.system()
    if system == "Darwin":
        return MacOSPlatformAdapter()
    return FuturePlatformAdapter(system)
