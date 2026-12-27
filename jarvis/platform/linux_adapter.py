"""Linux platform adapter with XDG `.desktop` apps, PipeWire/PulseAudio, NetworkManager, and X11/Wayland session awareness."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Optional

from jarvis.platform.base import BasePlatformAdapter, PlatformOperationResult
from jarvis.platform.detection import PlatformInfo

_LINUX_SUPPORTED_CAPABILITIES = frozenset(
    {
        "app_launch",
        "app_close",
        "file_open",
        "file_management",
        "volume_control",
        "brightness_control",
        "wifi_control",
        "bluetooth_control",
        "screen_capture",
        "clipboard_access",
        "desktop_notifications",
        "browser_control",
        "microphone_access",
        "system_automation",
    }
)


class LinuxPlatformAdapter(BasePlatformAdapter):
    """Linux adapter supporting X11 and Wayland desktop sessions cleanly without macOS assumptions."""

    os_name = "Linux"
    os_family = "linux"

    def __init__(self, platform_info: Optional[PlatformInfo] = None) -> None:
        super().__init__(platform_info=platform_info)
        self.os_name = "Linux"
        self.os_family = "linux"

    @property
    def display_server(self) -> Optional[str]:
        return self.get_platform_info().display_server

    @property
    def desktop_environment(self) -> Optional[str]:
        return self.get_platform_info().desktop_environment

    def supports_native_automation(self) -> bool:
        return True

    def supports_capability(self, capability: str) -> bool:
        if capability not in _LINUX_SUPPORTED_CAPABILITIES:
            return False
        if capability == "volume_control":
            return bool(shutil.which("wpctl") or shutil.which("pactl") or shutil.which("amixer"))
        if capability == "brightness_control":
            return bool(shutil.which("brightnessctl") or Path("/sys/class/backlight").is_dir())
        if capability == "wifi_control":
            return bool(shutil.which("nmcli"))
        if capability == "bluetooth_control":
            return bool(shutil.which("bluetoothctl") or shutil.which("rfkill"))
        if capability == "screen_capture":
            return bool(shutil.which("grim") or shutil.which("scrot") or shutil.which("gnome-screenshot"))
        if capability == "clipboard_access":
            return bool(shutil.which("wl-paste") or shutil.which("xclip") or shutil.which("xsel"))
        return True

    def get_session_limitations(self) -> List[str]:
        ds = (self.display_server or "unknown").lower()
        limits: List[str] = []
        if ds == "wayland":
            limits.extend(
                [
                    "Global window enumeration and cross-app focus switching are restricted by the Wayland compositor.",
                    "Global system-wide hotkeys may require desktop environment shortcut settings under Wayland.",
                    "Floating window transparency and always-on-top placement fall back to compositor rules when unsupported.",
                ]
            )
        return limits

    def open_desktop_app(self, app_name: str, *, new_instance: bool = False) -> PlatformOperationResult:
        import asyncio
        from jarvis.platform.linux_control import get_linux_app_controller

        ctrl = get_linux_app_controller()
        try:
            loop = asyncio.get_running_loop()
            if loop.is_running():
                resolved = ctrl.resolve_app(app_name)
                if resolved is None:
                    return PlatformOperationResult(
                        success=False,
                        supported=True,
                        status="unavailable",
                        platform="Linux",
                        operation="open_desktop_app",
                        message=f"Application '{app_name}' not found.",
                    )
                return PlatformOperationResult(
                    success=True,
                    supported=True,
                    status="success",
                    platform="Linux",
                    operation="open_desktop_app",
                    message=f"Resolved Linux desktop app '{resolved.name}'.",
                    data={"desktop_id": resolved.desktop_id},
                )
        except RuntimeError:
            pass

        res = asyncio.run(ctrl.manage_app(action="open", app_name=app_name, new_window=new_instance))
        return PlatformOperationResult(
            success=bool(res.get("success")),
            supported=True,
            status="success" if res.get("success") else "unavailable",
            platform="Linux",
            operation="open_desktop_app",
            message=str(res.get("output") or ""),
            verified=bool(res.get("verified")),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )

    def get_system_volume(self) -> PlatformOperationResult:
        from jarvis.platform.linux_control import get_linux_system_controller

        vol, muted, backend, err = get_linux_system_controller().get_volume_state()
        if vol is None:
            return PlatformOperationResult(
                success=False,
                supported=True,
                status="unavailable",
                platform="Linux",
                operation="get_system_volume",
                message=err or "Linux audio control unavailable.",
                error=err,
            )
        return PlatformOperationResult(
            success=True,
            supported=True,
            status="success",
            platform="Linux",
            operation="get_system_volume",
            message=f"Volume is {vol}% ({backend}).",
            verified=True,
            data={"volume": vol, "muted": muted, "backend": backend},
        )

    def set_system_volume(self, level: int) -> PlatformOperationResult:
        from jarvis.platform.linux_control import get_linux_system_controller

        ok, backend, vol, muted = get_linux_system_controller().set_volume_percent(level)
        return PlatformOperationResult(
            success=ok,
            supported=True,
            status="success" if ok else "unavailable",
            platform="Linux",
            operation="set_system_volume",
            message=f"Volume set to {vol}% ({backend})." if ok else "Linux audio backend unavailable.",
            verified=ok,
            data={"volume": vol, "muted": muted, "backend": backend},
        )

    def check_vision_permissions(self) -> dict:
        cam = self.check_camera_permissions()
        scr = self.check_screen_permissions()
        return {
            "screen_recording": bool(scr.get("granted", True)),
            "camera": bool(cam.get("granted", True)),
            "accessibility": (self.display_server or "").lower() == "x11",
        }

    def get_displays(self) -> list:
        from jarvis.platform.vision_backend import linux_get_displays

        return linux_get_displays()

    def check_all_permissions(self) -> dict:
        mic = self.check_audio_permissions()
        cam = self.check_camera_permissions()
        scr = self.check_screen_permissions()
        ds = (self.display_server or "unknown").lower()
        return {
            "microphone": {
                "label": "Microphone",
                "status": mic.get("status", "granted"),
                "granted": bool(mic.get("granted", True)),
                "backend": mic.get("backend", "pipewire"),
                "reason": "Required for wake-word detection and voice commands.",
            },
            "camera": {
                "label": "Camera",
                "status": cam.get("status", "unknown"),
                "granted": bool(cam.get("granted", True)),
                "backend": cam.get("backend", "v4l2"),
                "reason": "Required only when capturing a camera frame.",
            },
            "screen_recording": {
                "label": "Screen Capture",
                "status": scr.get("status", "unknown"),
                "granted": bool(scr.get("granted", True)),
                "backend": scr.get("backend", f"linux_{ds}"),
                "reason": "Required when asking JARVIS to inspect or capture your screen.",
            },
            "accessibility": {
                "label": "Window Control",
                "status": "granted" if ds == "x11" else "restricted",
                "granted": ds == "x11",
                "backend": ds,
                "reason": (
                    "Supported under X11 (wmctrl/xdotool)."
                    if ds == "x11"
                    else "Restricted by Wayland compositor security isolation."
                ),
            },
        }
