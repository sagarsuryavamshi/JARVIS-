"""Centralized platform adapter selection and caching registry."""

from __future__ import annotations

from typing import Dict, Optional

from jarvis.platform.base import BasePlatformAdapter, PlatformAdapter
from jarvis.platform.capabilities import PlatformCapabilityRegistry
from jarvis.platform.detection import PlatformInfo, detect_platform_info
from jarvis.platform.linux_adapter import LinuxPlatformAdapter
from jarvis.platform.macos_adapter import MacOSPlatformAdapter
from jarvis.platform.windows_adapter import WindowsPlatformAdapter


class FuturePlatformAdapter(BasePlatformAdapter):
    """Backward-compatible generic fallback adapter for unrecognized or future OSes."""

    def __init__(self, os_name: str, platform_info: Optional[PlatformInfo] = None) -> None:
        super().__init__(platform_info=platform_info)
        self.os_name = os_name


class PlatformAdapterRegistry:
    """Selects and caches the active OS adapter and capability registry without repeating detection."""

    def __init__(self) -> None:
        self._adapter_cache: Dict[str, PlatformAdapter] = {}
        self._capability_cache: Dict[str, PlatformCapabilityRegistry] = {}
        self._override_adapter: Optional[PlatformAdapter] = None
        self._override_info: Optional[PlatformInfo] = None

    def set_override(
        self,
        *,
        adapter: Optional[PlatformAdapter] = None,
        platform_info: Optional[PlatformInfo] = None,
    ) -> None:
        """Override platform detection/adapter cleanly (primarily for deterministic cross-platform tests)."""
        self._override_adapter = adapter
        self._override_info = platform_info
        self._capability_cache.clear()

    def clear_override(self) -> None:
        self._override_adapter = None
        self._override_info = None
        self._capability_cache.clear()

    def clear_cache(self) -> None:
        self._adapter_cache.clear()
        self._capability_cache.clear()

    def get_platform_info(self) -> PlatformInfo:
        if self._override_info is not None:
            return self._override_info
        return detect_platform_info()

    def select_adapter_for_info(self, info: PlatformInfo) -> PlatformAdapter:
        """Instantiate the appropriate adapter purely from `info` without mutating host state."""
        if info.os_family == "macos":
            return MacOSPlatformAdapter(platform_info=info)
        if info.os_family == "windows":
            return WindowsPlatformAdapter(platform_info=info)
        if info.os_family == "linux":
            return LinuxPlatformAdapter(platform_info=info)
        return FuturePlatformAdapter(info.os_name, platform_info=info)

    def get_adapter(self, platform_info: Optional[PlatformInfo] = None) -> PlatformAdapter:
        if platform_info is None and self._override_adapter is not None:
            return self._override_adapter
        info = platform_info or self.get_platform_info()
        cache_key = f"{info.platform_target}:{info.os_family}:{info.os_name}:{info.display_server or ''}"
        cached = self._adapter_cache.get(cache_key)
        if cached is None:
            cached = self.select_adapter_for_info(info)
            self._adapter_cache[cache_key] = cached
        return cached

    def get_capability_registry(self, platform_info: Optional[PlatformInfo] = None) -> PlatformCapabilityRegistry:
        info = platform_info or self.get_platform_info()
        adapter = self.get_adapter(platform_info=info)
        cache_key = (
            f"override:{id(self._override_adapter)}"
            if (platform_info is None and self._override_adapter is not None)
            else f"{info.platform_target}:{info.os_family}:{info.os_name}:{info.display_server or ''}"
        )
        cached = self._capability_cache.get(cache_key)
        if cached is None:
            cached = PlatformCapabilityRegistry(adapter=adapter, platform_info=info)
            self._capability_cache[cache_key] = cached
        return cached


_DEFAULT_REGISTRY = PlatformAdapterRegistry()


def get_platform_adapter_registry() -> PlatformAdapterRegistry:
    return _DEFAULT_REGISTRY


def get_platform_adapter() -> PlatformAdapter:
    """Return the cached active OS platform adapter."""
    return _DEFAULT_REGISTRY.get_adapter()


def get_capability_registry() -> PlatformCapabilityRegistry:
    """Return the cached active platform capability registry."""
    return _DEFAULT_REGISTRY.get_capability_registry()
