"""Platform adapter interface isolating OS-specific automation for macOS, Windows, and Linux."""

from __future__ import annotations

import platform
from typing import Protocol, runtime_checkable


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


class MacOSPlatformAdapter:
    """macOS implementation backed by Quartz and AppleScript/osascript."""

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


class FuturePlatformAdapter:
    """Placeholder adapter for future Windows/Linux implementations."""

    def __init__(self, os_name: str) -> None:
        self.os_name = os_name

    def is_shift_pressed(self) -> bool:
        return False

    def supports_native_automation(self) -> bool:
        return False


def get_platform_adapter() -> PlatformAdapter:
    """Return the active OS platform adapter."""
    system = platform.system()
    if system == "Darwin":
        return MacOSPlatformAdapter()
    return FuturePlatformAdapter(system)
