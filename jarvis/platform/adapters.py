"""Backward-compatible platform adapter facade delegating to modular adapters and registry."""

from __future__ import annotations

from jarvis.platform.base import BasePlatformAdapter, PlatformAdapter, PlatformOperationResult, unsupported_result
from jarvis.platform.linux_adapter import LinuxPlatformAdapter
from jarvis.platform.macos_adapter import MacOSPlatformAdapter
from jarvis.platform.registry import (
    FuturePlatformAdapter,
    PlatformAdapterRegistry,
    get_capability_registry,
    get_platform_adapter,
    get_platform_adapter_registry,
)
from jarvis.platform.windows_adapter import WindowsPlatformAdapter

__all__ = [
    "BasePlatformAdapter",
    "FuturePlatformAdapter",
    "LinuxPlatformAdapter",
    "MacOSPlatformAdapter",
    "PlatformAdapter",
    "PlatformAdapterRegistry",
    "PlatformOperationResult",
    "WindowsPlatformAdapter",
    "get_capability_registry",
    "get_platform_adapter",
    "get_platform_adapter_registry",
    "unsupported_result",
]
