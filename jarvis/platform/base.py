"""Shared platform adapter protocol, structured results, and cross-platform base behavior."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

from jarvis.platform.detection import PlatformInfo

OperationStatus = Literal[
    "success",
    "unsupported",
    "permission_denied",
    "dependency_missing",
    "unavailable",
    "invalid_args",
    "blocked",
    "error",
]


@dataclass(frozen=True)
class PlatformOperationResult:
    """Normalized structured outcome returned by platform adapter operations."""

    success: bool
    supported: bool
    status: OperationStatus
    platform: str
    operation: str
    message: str
    verified: bool = False
    requires_permission: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "supported": self.supported,
            "status": self.status,
            "platform": self.platform,
            "operation": self.operation,
            "message": self.message,
            "verified": self.verified,
            "requires_permission": self.requires_permission,
            "data": dict(self.data),
            "error": self.error,
        }


def unsupported_result(
    platform_name: str,
    operation: str,
    reason: str,
    *,
    dependency: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> PlatformOperationResult:
    """Build a consistent non-simulated unsupported-capability result."""
    payload: Dict[str, Any] = dict(extra or {})
    if dependency:
        payload["missing_dependency"] = dependency
    return PlatformOperationResult(
        success=False,
        supported=False,
        status="unsupported",
        platform=platform_name,
        operation=operation,
        message=reason,
        verified=False,
        data=payload,
        error=reason,
    )


@runtime_checkable
class PlatformAdapter(Protocol):
    """OS-independent contract for desktop automation adapters across macOS, Windows, and Linux."""

    os_name: str
    os_family: str

    def get_platform_info(self) -> PlatformInfo:
        """Return normalized OS, architecture, and runtime metadata."""
        ...

    def is_shift_pressed(self) -> bool:
        """Return True if either Shift modifier key is currently held."""
        ...

    def supports_native_automation(self) -> bool:
        """Return True if native OS automation is implemented on this platform."""
        ...

    def supports_capability(self, capability: str) -> bool:
        """Return True when the adapter provides native/local support for `capability`."""
        ...

    def check_vision_permissions(self) -> Dict[str, bool]:
        """Return local OS permission status for screen_recording, camera, and accessibility."""
        ...

    def check_all_permissions(self) -> Dict[str, Dict[str, Any]]:
        """Inspect relevant OS permissions without requesting elevation automatically."""
        ...

    def check_permission(self, permission: str) -> PlatformOperationResult:
        """Return structured status for a specific OS permission identifier."""
        ...

    def get_displays(self) -> List[Dict[str, Any]]:
        """Return connected display descriptors with bounds and scale factor."""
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

    async def launch_app(
        self,
        app_name: str,
        *,
        action: str = "open",
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        ...

    async def close_app(
        self,
        app_name: str,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        ...

    async def check_app_status(self, app_name: str) -> PlatformOperationResult:
        ...

    async def open_file(
        self,
        path: str,
        *,
        app_name: Optional[str] = None,
        authorized_roots: Optional[Sequence[Path]] = None,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        ...

    async def open_folder(
        self,
        path: str,
        *,
        authorized_roots: Optional[Sequence[Path]] = None,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        ...

    async def get_volume(
        self,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        ...

    async def set_volume(
        self,
        level: int,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        ...

    async def get_brightness(
        self,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        ...

    async def set_brightness(
        self,
        level: int,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        ...

    async def capture_screenshot(
        self,
        filename: Optional[str] = None,
        directory: Optional[str] = None,
        *,
        authorized_roots: Optional[Sequence[Path]] = None,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        ...

    async def get_clipboard(self, *, authorized: bool = False) -> PlatformOperationResult:
        ...

    async def set_clipboard(self, text: str, *, authorized: bool = False) -> PlatformOperationResult:
        ...


class BasePlatformAdapter:
    """Shared base providing safe unsupported defaults for cross-platform adapters."""

    os_name: str = "Unknown"
    os_family: str = "unknown"
    _deferred_note: str = "Native platform automation is not implemented for this operating system yet."

    def __init__(self, platform_info: Optional[PlatformInfo] = None) -> None:
        self._platform_info = platform_info
        if platform_info is not None:
            self.os_name = platform_info.os_name
            self.os_family = platform_info.os_family

    def get_platform_info(self) -> PlatformInfo:
        if self._platform_info is not None:
            return self._platform_info
        from jarvis.platform.detection import detect_platform_info

        return detect_platform_info()

    def is_shift_pressed(self) -> bool:
        return False

    def supports_native_automation(self) -> bool:
        return False

    def supports_capability(self, capability: str) -> bool:
        return False

    def check_vision_permissions(self) -> Dict[str, bool]:
        return {"screen_recording": False, "camera": False, "accessibility": False}

    def check_all_permissions(self) -> Dict[str, Dict[str, Any]]:
        return {}

    def check_permission(self, permission: str) -> PlatformOperationResult:
        return unsupported_result(
            self.os_family,
            f"check_permission:{permission}",
            self._deferred_note,
        )

    def get_displays(self) -> List[Dict[str, Any]]:
        return []

    def get_foreground_window(self) -> Optional[Dict[str, Any]]:
        return None

    def list_windows(self) -> List[Dict[str, Any]]:
        return []

    def save_text_with_dialog(self, suggested_filename: str, content: str) -> Optional[str]:
        return None

    @staticmethod
    def image_to_screen_coords(
        norm_x: float,
        norm_y: float,
        capture_bounds: Tuple[float, float, float, float],
    ) -> Tuple[float, float]:
        """Convert normalized [0..1] image coordinates into logical screen points."""
        bx, by, bw, bh = capture_bounds
        sx = bx + max(0.0, min(1.0, norm_x)) * bw
        sy = by + max(0.0, min(1.0, norm_y)) * bh
        return (round(sx, 1), round(sy, 1))

    async def launch_app(
        self,
        app_name: str,
        *,
        action: str = "open",
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "app_launch", self._deferred_note, extra={"app_name": app_name})

    async def close_app(
        self,
        app_name: str,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "app_close", self._deferred_note, extra={"app_name": app_name})

    async def check_app_status(self, app_name: str) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "app_status", self._deferred_note, extra={"app_name": app_name})

    async def open_file(
        self,
        path: str,
        *,
        app_name: Optional[str] = None,
        authorized_roots: Optional[Sequence[Path]] = None,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "file_open", self._deferred_note, extra={"path": path})

    async def open_folder(
        self,
        path: str,
        *,
        authorized_roots: Optional[Sequence[Path]] = None,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "folder_open", self._deferred_note, extra={"path": path})

    async def get_volume(
        self,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "get_volume", self._deferred_note)

    async def set_volume(
        self,
        level: int,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "set_volume", self._deferred_note)

    async def get_brightness(
        self,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "get_brightness", self._deferred_note)

    async def set_brightness(
        self,
        level: int,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "set_brightness", self._deferred_note)

    async def capture_screenshot(
        self,
        filename: Optional[str] = None,
        directory: Optional[str] = None,
        *,
        authorized_roots: Optional[Sequence[Path]] = None,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "screen_capture", self._deferred_note)

    async def get_clipboard(self, *, authorized: bool = False) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "clipboard_get", self._deferred_note)

    async def set_clipboard(self, text: str, *, authorized: bool = False) -> PlatformOperationResult:
        return unsupported_result(self.os_family, "clipboard_set", self._deferred_note)

    # ---- Cross-platform audio interfaces (Phase 12.4) ----

    def list_audio_inputs(self, *, sd_module: Any = None) -> List[Dict[str, Any]]:
        from jarvis.platform.audio_backend import enumerate_portaudio_devices

        return [d.to_dict() for d in enumerate_portaudio_devices(kind="input", sd_module=sd_module)]

    def list_audio_outputs(self, *, sd_module: Any = None) -> List[Dict[str, Any]]:
        from jarvis.platform.audio_backend import enumerate_portaudio_devices

        return [d.to_dict() for d in enumerate_portaudio_devices(kind="output", sd_module=sd_module)]

    def get_preferred_audio_backends(self) -> Tuple[str, ...]:
        from jarvis.platform.audio_backend import preferred_host_api_order

        return preferred_host_api_order(self.os_family)

    def check_audio_permissions(self) -> Dict[str, Any]:
        from jarvis.platform.audio_backend import check_audio_permission_status

        return check_audio_permission_status(self.os_family)

    def resolve_audio_input(
        self,
        preferred: Optional[Union[str, int]] = None,
        *,
        auto_fallback: bool = False,
        sd_module: Any = None,
    ) -> Dict[str, Any]:
        from jarvis.platform.audio_backend import enumerate_portaudio_devices, resolve_preferred_audio_device

        res = resolve_preferred_audio_device(
            enumerate_portaudio_devices(kind="input", sd_module=sd_module),
            kind="input",
            preferred=preferred,
            auto_fallback=auto_fallback,
            os_family=self.os_family,
        )
        return {
            "device": res.device.to_dict() if res.device is not None else None,
            "source": res.source,
            "requires_user_notice": res.requires_user_notice,
            "reason": res.reason,
        }

    def resolve_audio_output(
        self,
        preferred: Optional[Union[str, int]] = None,
        *,
        auto_fallback: bool = False,
        sd_module: Any = None,
    ) -> Dict[str, Any]:
        from jarvis.platform.audio_backend import enumerate_portaudio_devices, resolve_preferred_audio_device

        res = resolve_preferred_audio_device(
            enumerate_portaudio_devices(kind="output", sd_module=sd_module),
            kind="output",
            preferred=preferred,
            auto_fallback=auto_fallback,
            os_family=self.os_family,
        )
        return {
            "device": res.device.to_dict() if res.device is not None else None,
            "source": res.source,
            "requires_user_notice": res.requires_user_notice,
            "reason": res.reason,
        }

    # ---- Cross-platform vision interfaces (Phase 12.5) ----

    def check_camera_permissions(self) -> Dict[str, Any]:
        from jarvis.platform.vision_backend import check_camera_permission_status

        return check_camera_permission_status(self.os_family)

    def check_screen_permissions(self) -> Dict[str, Any]:
        from jarvis.platform.vision_backend import check_screen_permission_status

        return check_screen_permission_status(self.os_family)

    def list_cameras(self, *, probe_opencv_fallback: bool = False) -> List[Dict[str, Any]]:
        from jarvis.platform.vision_backend import enumerate_camera_devices

        return [
            c.to_dict()
            for c in enumerate_camera_devices(
                os_family=self.os_family,
                probe_opencv_fallback=probe_opencv_fallback,
            )
        ]

    def resolve_camera(
        self,
        preferred: Optional[Union[int, str]] = None,
        *,
        auto_fallback: bool = False,
        probe_opencv_fallback: bool = False,
    ) -> Dict[str, Any]:
        from jarvis.platform.vision_backend import enumerate_camera_devices, resolve_preferred_camera

        res = resolve_preferred_camera(
            enumerate_camera_devices(os_family=self.os_family, probe_opencv_fallback=probe_opencv_fallback),
            preferred=preferred,
            auto_fallback=auto_fallback,
        )
        return {
            "camera": res.camera.to_dict() if res.camera is not None else None,
            "source": res.source,
            "requires_user_notice": res.requires_user_notice,
            "reason": res.reason,
        }
