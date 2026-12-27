"""Platform capability identifiers, live status checks, and OS capability matrix."""

from __future__ import annotations

import importlib.util
import shutil
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, Iterable, Optional, Tuple

from jarvis.platform.base import PlatformAdapter
from jarvis.platform.detection import OSFamily, PlatformInfo


class CapabilityState(str, Enum):
    """Availability status of an individual capability on the active host."""

    AVAILABLE = "available"
    PERMISSION_REQUIRED = "permission_required"
    DEPENDENCY_MISSING = "dependency_missing"
    TEMPORARILY_UNAVAILABLE = "temporarily_unavailable"
    UNSUPPORTED = "unsupported"
    UNKNOWN = "unknown"


CAPABILITY_IDS: Tuple[str, ...] = (
    "app_launch",
    "app_close",
    "file_open",
    "file_management",
    "volume_control",
    "brightness_control",
    "wifi_control",
    "bluetooth_control",
    "screen_capture",
    "camera_access",
    "microphone_access",
    "clipboard_access",
    "browser_control",
    "desktop_notifications",
    "system_automation",
)

# Maps registered tool names to required platform capability IDs.
# Portable tools (e.g. web_search, manage_memory, read_file_content, manage_file) do not block on OS native UI.
TOOL_CAPABILITY_MAP: Dict[str, Tuple[str, ...]] = {
    "manage_application": ("app_launch",),
    "open_item": ("file_open",),
    "system_audio_display": ("volume_control",),
    "get_system_info": ("system_automation",),
    "media_control": ("system_automation",),
    "window_shortcut": ("system_automation",),
    "power_action": ("system_automation",),
    "capture_screenshot": ("screen_capture",),
    "observe_screen": ("screen_capture",),
    "visual_click_target": ("system_automation",),
    "camera_control": ("camera_access",),
    "camera_observe": ("camera_access",),
    "system_connectivity": ("wifi_control",),
    "open_system_settings": ("system_automation",),
    "youtube_chrome": ("system_automation",),
    "browser_open": ("browser_control",),
    "browser_read_page": ("browser_control",),
    "browser_search_google": ("browser_control",),
    "browser_get_tabs": ("browser_control",),
    "browser_close_tab": ("browser_control",),
    "browser_interact": ("browser_control",),
    "manage_file": ("file_management",),
    "search_files": ("file_management",),
    "read_file_content": ("file_management",),
    "organize_downloads": ("file_management",),
}

# Cross-platform design matrix across macOS, Windows, and Linux for documentation & diagnostics.
OS_CAPABILITY_MATRIX: Dict[str, Dict[OSFamily, str]] = {
    "app_launch": {"macos": "supported", "windows": "supported", "linux": "supported"},
    "app_close": {"macos": "supported", "windows": "supported", "linux": "supported"},
    "file_open": {"macos": "supported", "windows": "supported", "linux": "supported"},
    "file_management": {"macos": "already_portable", "windows": "already_portable", "linux": "already_portable"},
    "volume_control": {"macos": "supported", "windows": "supported", "linux": "supported"},
    "brightness_control": {"macos": "supported", "windows": "supported", "linux": "partially_implemented"},
    "wifi_control": {"macos": "supported", "windows": "supported", "linux": "supported"},
    "bluetooth_control": {"macos": "supported", "windows": "supported", "linux": "supported"},
    "screen_capture": {"macos": "supported", "windows": "supported", "linux": "partially_implemented"},
    "camera_access": {"macos": "supported", "windows": "partially_implemented", "linux": "partially_implemented"},
    "microphone_access": {"macos": "already_portable", "windows": "already_portable", "linux": "already_portable"},
    "clipboard_access": {"macos": "supported", "windows": "partially_implemented", "linux": "partially_implemented"},
    "browser_control": {"macos": "already_portable", "windows": "already_portable", "linux": "already_portable"},
    "desktop_notifications": {"macos": "supported", "windows": "supported", "linux": "supported"},
    "system_automation": {"macos": "supported", "windows": "supported", "linux": "partially_implemented"},
}


@dataclass(frozen=True)
class CapabilityStatus:
    """Resolved status of one capability on the current platform."""

    capability: str
    state: CapabilityState
    supported: bool
    available: bool
    reason: str = ""
    requires_permission: Optional[str] = None
    missing_dependency: Optional[str] = None
    os_family: str = ""

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["state"] = self.state.value
        return payload


def _module_exists(mod_name: str) -> bool:
    return importlib.util.find_spec(mod_name) is not None


class PlatformCapabilityRegistry:
    """Determines capability & tool availability for the active platform safely without blocking startup."""

    def __init__(self, adapter: PlatformAdapter, platform_info: PlatformInfo) -> None:
        self.adapter = adapter
        self.platform_info = platform_info
        self._cache: Dict[str, CapabilityStatus] = {}

    def invalidate(self) -> None:
        self._cache.clear()

    def _evaluate(self, capability: str) -> CapabilityStatus:
        os_fam = self.platform_info.os_family
        if capability not in CAPABILITY_IDS:
            return CapabilityStatus(
                capability=capability,
                state=CapabilityState.UNKNOWN,
                supported=False,
                available=False,
                reason=f"Unregistered capability identifier '{capability}'.",
                os_family=os_fam,
            )

        # Portable Python capabilities available regardless of OS
        if capability == "file_management":
            return CapabilityStatus(
                capability=capability,
                state=CapabilityState.AVAILABLE,
                supported=True,
                available=True,
                reason="Handled via cross-platform pathlib and security sandbox.",
                os_family=os_fam,
            )

        if capability == "browser_control":
            if _module_exists("playwright"):
                return CapabilityStatus(
                    capability=capability,
                    state=CapabilityState.AVAILABLE,
                    supported=True,
                    available=True,
                    reason="Playwright browser runtime available.",
                    os_family=os_fam,
                )
            return CapabilityStatus(
                capability=capability,
                state=CapabilityState.DEPENDENCY_MISSING,
                supported=True,
                available=False,
                reason="Playwright Python package is not installed.",
                missing_dependency="playwright",
                os_family=os_fam,
            )

        if capability == "microphone_access":
            if _module_exists("sounddevice"):
                return CapabilityStatus(
                    capability=capability,
                    state=CapabilityState.AVAILABLE,
                    supported=True,
                    available=True,
                    reason="sounddevice audio backend available.",
                    os_family=os_fam,
                )
            return CapabilityStatus(
                capability=capability,
                state=CapabilityState.DEPENDENCY_MISSING,
                supported=True,
                available=False,
                reason="sounddevice Python package is not installed.",
                missing_dependency="sounddevice",
                os_family=os_fam,
            )

        if capability == "camera_access":
            if os_fam == "macos":
                return CapabilityStatus(
                    capability=capability,
                    state=CapabilityState.AVAILABLE,
                    supported=True,
                    available=True,
                    reason="Supported via macOS AVFoundation / OpenCV.",
                    requires_permission="camera",
                    os_family=os_fam,
                )
            if _module_exists("cv2"):
                return CapabilityStatus(
                    capability=capability,
                    state=CapabilityState.AVAILABLE,
                    supported=True,
                    available=True,
                    reason="Portable OpenCV camera capture available; native permission probe deferred.",
                    os_family=os_fam,
                )
            return CapabilityStatus(
                capability=capability,
                state=CapabilityState.DEPENDENCY_MISSING,
                supported=False,
                available=False,
                reason=f"Camera capture unavailable on {os_fam} without OpenCV.",
                missing_dependency="opencv-python-headless",
                os_family=os_fam,
            )

        # OS-native automation capabilities delegated to active PlatformAdapter
        if self.adapter.supports_capability(capability):
            if capability == "screen_capture" and os_fam == "macos" and not shutil.which("screencapture"):
                return CapabilityStatus(
                    capability=capability,
                    state=CapabilityState.DEPENDENCY_MISSING,
                    supported=True,
                    available=False,
                    reason="macOS screencapture binary was not found on PATH.",
                    missing_dependency="screencapture",
                    os_family=os_fam,
                )
            if capability == "clipboard_access" and os_fam == "macos" and not (
                shutil.which("pbcopy") and shutil.which("pbpaste")
            ):
                return CapabilityStatus(
                    capability=capability,
                    state=CapabilityState.DEPENDENCY_MISSING,
                    supported=True,
                    available=False,
                    reason="macOS pbcopy/pbpaste binaries not found on PATH.",
                    missing_dependency="pbcopy",
                    os_family=os_fam,
                )
            perm_hint = None
            if capability == "screen_capture":
                perm_hint = "screen_recording"
            elif capability in ("system_automation", "app_close"):
                perm_hint = "accessibility"
            return CapabilityStatus(
                capability=capability,
                state=CapabilityState.AVAILABLE,
                supported=True,
                available=True,
                reason=f"Supported natively on {self.platform_info.os_name}.",
                requires_permission=perm_hint,
                os_family=os_fam,
            )

        phase_hint = "Phase 12.2" if os_fam == "windows" else "Phase 12.3" if os_fam == "linux" else "a future phase"
        extra = ""
        if os_fam == "linux" and self.platform_info.display_server:
            extra = f" (session: {self.platform_info.display_server})"
        return CapabilityStatus(
            capability=capability,
            state=CapabilityState.UNSUPPORTED,
            supported=False,
            available=False,
            reason=f"Capability '{capability}' is not implemented for {os_fam}{extra}; planned for {phase_hint}.",
            os_family=os_fam,
        )

    def get(self, capability: str, *, refresh: bool = False) -> CapabilityStatus:
        if refresh or capability not in self._cache:
            self._cache[capability] = self._evaluate(capability)
        return self._cache[capability]

    def list_all(self, *, refresh: bool = False) -> Dict[str, CapabilityStatus]:
        return {cap: self.get(cap, refresh=refresh) for cap in CAPABILITY_IDS}

    def is_supported(self, capability: str) -> bool:
        return self.get(capability).supported

    def get_tool_requirements(self, tool_name: str) -> Tuple[str, ...]:
        return TOOL_CAPABILITY_MAP.get(tool_name, ())

    def is_tool_supported(self, tool_name: str) -> bool:
        reqs = TOOL_CAPABILITY_MAP.get(tool_name)
        if not reqs:
            return True
        return all(self.get(cap).available or self.get(cap).state == CapabilityState.PERMISSION_REQUIRED for cap in reqs)

    def describe_tool_unavailability(self, tool_name: str) -> Optional[str]:
        reqs = TOOL_CAPABILITY_MAP.get(tool_name, ())
        for cap in reqs:
            st = self.get(cap)
            if st.state in (
                CapabilityState.UNSUPPORTED,
                CapabilityState.DEPENDENCY_MISSING,
                CapabilityState.TEMPORARILY_UNAVAILABLE,
            ):
                return st.reason
        return None

    @staticmethod
    def capability_matrix() -> Dict[str, Dict[str, str]]:
        return {cap: dict(row) for cap, row in OS_CAPABILITY_MATRIX.items()}

    def snapshot(self, *, extra_capabilities: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        caps = self.list_all()
        if extra_capabilities:
            for c in extra_capabilities:
                caps[c] = self.get(c)
        return {
            "platform": self.platform_info.to_dict(),
            "capabilities": {k: v.to_dict() for k, v in caps.items()},
        }
