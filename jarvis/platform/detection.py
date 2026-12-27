"""Centralized operating system, CPU architecture, and runtime environment detection."""

from __future__ import annotations

import os
import platform as _platform
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Dict, Literal, Mapping, Optional

OSFamily = Literal["macos", "windows", "linux", "unknown"]
Architecture = Literal["arm64", "x64", "x86", "unknown"]
PlatformTarget = Literal[
    "macos_apple_silicon",
    "macos_intel",
    "windows_x64",
    "windows_arm64",
    "linux_x64",
    "linux_arm64",
    "unknown",
]
RuntimeEnvironment = Literal["packaged", "development"]


@dataclass(frozen=True)
class PlatformInfo:
    """Normalized host platform descriptor cached across the application lifecycle."""

    os_name: str
    os_family: OSFamily
    os_version: str
    os_release: str
    architecture: Architecture
    raw_architecture: str
    platform_target: PlatformTarget
    environment: RuntimeEnvironment
    display_server: Optional[str] = None
    desktop_environment: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_os_family(system_name: str) -> OSFamily:
    """Map raw OS identifier strings (`platform.system()`) to a normalized OS family."""
    norm = (system_name or "").strip().lower()
    if norm in ("darwin", "macos", "mac os x", "osx"):
        return "macos"
    if norm in ("windows", "win32", "win64", "cygwin", "msys"):
        return "windows"
    if norm.startswith("linux"):
        return "linux"
    return "unknown"


def normalize_architecture(machine: str) -> Architecture:
    """Normalize CPU architecture identifiers across Python/OS conventions."""
    norm = (machine or "").strip().lower()
    if norm in ("arm64", "aarch64", "arm64e", "armv8", "armv8l"):
        return "arm64"
    if norm in ("x86_64", "amd64", "x64", "em64t"):
        return "x64"
    if norm in ("i386", "i686", "x86", "win32"):
        return "x86"
    return "unknown"


def resolve_platform_target(os_family: OSFamily, arch: Architecture) -> PlatformTarget:
    """Resolve the canonical target tuple for adapter & capability selection."""
    mapping: Dict[tuple[OSFamily, Architecture], PlatformTarget] = {
        ("macos", "arm64"): "macos_apple_silicon",
        ("macos", "x64"): "macos_intel",
        ("windows", "x64"): "windows_x64",
        ("windows", "arm64"): "windows_arm64",
        ("linux", "x64"): "linux_x64",
        ("linux", "arm64"): "linux_arm64",
    }
    return mapping.get((os_family, arch), "unknown")


def detect_linux_session_metadata(
    env: Optional[Mapping[str, str]] = None,
) -> tuple[Optional[str], Optional[str]]:
    """Inspect X11/Wayland session and desktop environment from environment variables without subprocesses."""
    environ = env if env is not None else os.environ
    session_type = (environ.get("XDG_SESSION_TYPE") or "").strip().lower()
    wayland_display = (environ.get("WAYLAND_DISPLAY") or "").strip()
    x11_display = (environ.get("DISPLAY") or "").strip()

    if session_type == "wayland" or wayland_display:
        display_server: Optional[str] = "wayland"
    elif session_type == "x11" or x11_display:
        display_server = "x11"
    else:
        display_server = "headless"

    desktop_env = (
        environ.get("XDG_CURRENT_DESKTOP")
        or environ.get("DESKTOP_SESSION")
        or ""
    ).strip() or None
    return display_server, desktop_env


def _detect_runtime_environment(env: Optional[Mapping[str, str]] = None) -> RuntimeEnvironment:
    environ = env if env is not None else os.environ
    use_os_dirs = (environ.get("JARVIS_USE_OS_DIRS") or "").strip().lower() in ("1", "true", "yes")
    has_bundle = bool((environ.get("JARVIS_RESOURCES_DIR") or "").strip())
    return "packaged" if (use_os_dirs or has_bundle) else "development"


def build_platform_info(
    *,
    os_name: Optional[str] = None,
    os_version: Optional[str] = None,
    os_release: Optional[str] = None,
    machine: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    environment: Optional[RuntimeEnvironment] = None,
) -> PlatformInfo:
    """Build a normalized `PlatformInfo` from explicit values or standard-library probes."""
    raw_os = os_name if os_name is not None else _platform.system()
    os_family = normalize_os_family(raw_os)
    raw_arch = machine if machine is not None else _platform.machine()
    arch = normalize_architecture(raw_arch)
    target = resolve_platform_target(os_family, arch)

    if os_version is not None:
        resolved_ver = os_version
    elif os_family == "macos":
        mac_ver = _platform.mac_ver()[0]
        resolved_ver = mac_ver or _platform.version()
    else:
        resolved_ver = _platform.version()

    resolved_release = os_release if os_release is not None else _platform.release()
    resolved_env = environment or _detect_runtime_environment(env)

    display_server: Optional[str] = None
    desktop_env: Optional[str] = None
    if os_family == "linux":
        display_server, desktop_env = detect_linux_session_metadata(env)

    return PlatformInfo(
        os_name=raw_os or "Unknown",
        os_family=os_family,
        os_version=resolved_ver or "",
        os_release=resolved_release or "",
        architecture=arch,
        raw_architecture=raw_arch or "unknown",
        platform_target=target,
        environment=resolved_env,
        display_server=display_server,
        desktop_environment=desktop_env,
    )


@lru_cache(maxsize=1)
def detect_platform_info() -> PlatformInfo:
    """Return cached normalized platform metadata for the current host."""
    return build_platform_info()


def clear_platform_detection_cache() -> None:
    """Clear the cached host `PlatformInfo` (used primarily by tests)."""
    detect_platform_info.cache_clear()
