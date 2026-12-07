"""Cross-platform path resolution, hardware detection, and OS adapter interfaces."""

from jarvis.platform.adapters import MacOSPlatformAdapter, PlatformAdapter, get_platform_adapter
from jarvis.platform.hardware import HardwareProfile, detect_hardware_profile
from jarvis.platform.paths import AppPaths, resolve_app_paths

__all__ = [
    "AppPaths",
    "HardwareProfile",
    "MacOSPlatformAdapter",
    "PlatformAdapter",
    "detect_hardware_profile",
    "get_platform_adapter",
    "resolve_app_paths",
]
