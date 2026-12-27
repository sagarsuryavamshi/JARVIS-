"""Windows platform adapter integrating Phase 12.2 native app control with Phase 12.1 foundation."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from jarvis.platform.base import BasePlatformAdapter, PlatformOperationResult
from jarvis.platform.detection import PlatformInfo

# Capabilities implemented on Windows through Phase 12.3
_WINDOWS_SUPPORTED_CAPABILITIES = frozenset(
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
        "browser_control",
        "microphone_access",
        "system_automation",
    }
)


class WindowsPlatformAdapter(BasePlatformAdapter):
    """Windows adapter delegating app/window/file ops to `windows_apps` and ToolRegistry securely."""

    os_name = "Windows"
    os_family = "windows"
    _deferred_note = "This Windows system control capability is deferred to a later Phase 12 subphase."

    def __init__(self, platform_info: Optional[PlatformInfo] = None) -> None:
        super().__init__(platform_info=platform_info)
        self.os_name = "Windows"
        self.os_family = "windows"

    def supports_native_automation(self) -> bool:
        return True

    def supports_capability(self, capability: str) -> bool:
        return capability in _WINDOWS_SUPPORTED_CAPABILITIES

    def check_vision_permissions(self) -> Dict[str, bool]:
        cam = self.check_camera_permissions()
        scr = self.check_screen_permissions()
        return {
            "screen_recording": bool(scr.get("granted", True)),
            "camera": bool(cam.get("granted", True)),
            "accessibility": False,
        }

    def get_displays(self) -> List[Dict[str, Any]]:
        from jarvis.platform.vision_backend import windows_get_displays

        return windows_get_displays()

    def check_all_permissions(self) -> Dict[str, Dict[str, Any]]:
        mic = self.check_audio_permissions()
        cam = self.check_camera_permissions()
        scr = self.check_screen_permissions()
        return {
            "microphone": {
                "label": "Microphone",
                "status": mic.get("status", "unknown"),
                "granted": bool(mic.get("granted", True)),
                "backend": mic.get("backend", "wasapi"),
                "settings_url": mic.get("settings_url", "ms-settings:privacy-microphone"),
                "reason": "Required for wake-word detection, voice commands, and speaker verification.",
            },
            "camera": {
                "label": "Camera",
                "status": cam.get("status", "unknown"),
                "granted": bool(cam.get("granted", True)),
                "backend": cam.get("backend", "media_foundation"),
                "settings_url": cam.get("settings_url", "ms-settings:privacy-webcam"),
                "reason": "Required only when you explicitly capture a camera frame or run live preview.",
            },
            "screen_recording": {
                "label": "Screen Capture",
                "status": scr.get("status", "granted"),
                "granted": bool(scr.get("granted", True)),
                "backend": scr.get("backend", "windows_gdi_capture"),
                "reason": "Required when asking JARVIS to read or analyze your screen.",
            },
        }

    def _from_outcome(self, operation: str, outcome: Dict[str, Any]) -> PlatformOperationResult:
        ok = bool(outcome.get("success", False))
        err = outcome.get("error")
        status: Any = "success" if ok else "error"
        if not ok:
            low = str(err or outcome.get("output") or "").lower()
            if "permission" in low or "approval" in low or "protected" in low:
                status = "permission_denied"
            elif "not installed" in low or "couldn't find" in low or "unavailable" in low:
                status = "unavailable"
            elif "ambiguous" in low:
                status = "invalid_args"
        return PlatformOperationResult(
            success=ok,
            supported=True,
            status=status,
            platform=self.os_family,
            operation=operation,
            message=str(outcome.get("output") or ""),
            verified=bool(outcome.get("verified", False)),
            data=dict(outcome.get("data") or {}),
            error=str(err) if err is not None else None,
        )

    def list_windows(self) -> List[Dict[str, Any]]:
        from jarvis.platform.windows_apps import get_windows_app_controller

        wins = get_windows_app_controller().backend.list_windows()
        return [
            {
                "window_id": w.window_id,
                "owner_pid": w.pid,
                "process_name": w.process_name,
                "app_name": w.app_name,
                "window_title": w.title,
                "minimized": w.minimized,
                "maximized": w.maximized,
                "focused": w.focused,
                "x": w.x,
                "y": w.y,
                "width": w.width,
                "height": w.height,
            }
            for w in wins
        ]

    def get_foreground_window(self) -> Optional[Dict[str, Any]]:
        for w in self.list_windows():
            if w.get("focused"):
                return w
        wins = self.list_windows()
        return wins[0] if wins else None

    async def check_app_status(self, app_name: str) -> PlatformOperationResult:
        from jarvis.platform.windows_apps import get_windows_app_controller

        info = await asyncio.to_thread(get_windows_app_controller().check_availability, app_name)
        installed = bool(info.get("installed"))
        running = bool(info.get("running"))
        if info.get("ambiguous"):
            msg = f"Multiple applications matched '{app_name}': {', '.join(info.get('candidates') or [])}."
        elif installed:
            msg = f"{info.get('app_name', app_name)} is {'running' if running else 'installed (not running)'}."
        else:
            msg = f"I couldn't find {app_name} on this computer."
        return PlatformOperationResult(
            success=installed,
            supported=True,
            status="success" if installed else "unavailable",
            platform=self.os_family,
            operation="app_status",
            message=msg,
            verified=True,
            data=dict(info),
        )

    async def launch_app(
        self,
        app_name: str,
        *,
        action: str = "open",
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
        new_window: bool = False,
    ) -> PlatformOperationResult:
        act = action if action in ("open", "switch", "minimize", "maximize", "restore") else "open"
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "manage_application",
                {"action": act, "app_name": app_name, "new_window": new_window},
                session_id=session_id,
                personality_id=personality_id,
                approval_id=approval_id,
            )
            return PlatformOperationResult(
                success=bool(t_res.success),
                supported=True,
                status="success" if t_res.success else "error",
                platform=self.os_family,
                operation="app_launch",
                message=str(t_res.output),
                verified=bool(t_res.verified),
                data=dict(t_res.data or {}),
                error=t_res.error,
            )

        from jarvis.platform.windows_apps import get_windows_app_controller

        outcome = await get_windows_app_controller().manage_app(
            action=act,
            app_name=app_name,
            new_window=new_window,
        )
        return self._from_outcome("app_launch", outcome)

    async def close_app(
        self,
        app_name: str,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
        approval_id: Optional[str] = None,
    ) -> PlatformOperationResult:
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "manage_application",
                {"action": "close", "app_name": app_name},
                session_id=session_id,
                personality_id=personality_id,
                approval_id=approval_id,
            )
            return PlatformOperationResult(
                success=bool(t_res.success),
                supported=True,
                status="success" if t_res.success else "error",
                platform=self.os_family,
                operation="app_close",
                message=str(t_res.output),
                verified=bool(t_res.verified),
                data=dict(t_res.data or {}),
                error=t_res.error,
            )

        return PlatformOperationResult(
            success=False,
            supported=True,
            status="permission_denied",
            platform=self.os_family,
            operation="app_close",
            message="Closing a Windows application requires authorized ToolRegistry & ApprovalManager execution.",
            requires_permission="approval",
            error="ToolRegistry required for confirmation-gated app_close.",
        )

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
        args: Dict[str, Any] = {"target": path}
        if app_name:
            args["app_name"] = app_name
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "open_item",
                args,
                session_id=session_id,
                personality_id=personality_id,
                approval_id=approval_id,
            )
            return PlatformOperationResult(
                success=bool(t_res.success),
                supported=True,
                status="success" if t_res.success else "error",
                platform=self.os_family,
                operation="file_open",
                message=str(t_res.output),
                verified=bool(t_res.verified),
                data=dict(t_res.data or {}),
                error=t_res.error,
            )

        from jarvis.platform.windows_apps import get_windows_app_controller

        outcome = await get_windows_app_controller().open_item(
            target=path,
            app_name=app_name,
            authorized_roots=authorized_roots,
        )
        return self._from_outcome("file_open", outcome)

    async def get_volume(
        self,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "system_audio_display",
                {"action": "get_volume"},
                session_id=session_id,
                personality_id=personality_id,
            )
            return self._from_outcome(
                "get_volume",
                {"success": t_res.success, "verified": t_res.verified, "output": t_res.output, "data": t_res.data, "error": t_res.error},
            )
        from jarvis.platform.windows_system import get_windows_system_controller

        return self._from_outcome("get_volume", await get_windows_system_controller().handle_audio_display(action="get_volume"))

    async def set_volume(
        self,
        level: int,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        clamped = max(0, min(100, int(level)))
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "system_audio_display",
                {"action": "set_volume", "level": clamped},
                session_id=session_id,
                personality_id=personality_id,
            )
            return self._from_outcome(
                "set_volume",
                {"success": t_res.success, "verified": t_res.verified, "output": t_res.output, "data": t_res.data, "error": t_res.error},
            )
        from jarvis.platform.windows_system import get_windows_system_controller

        return self._from_outcome(
            "set_volume", await get_windows_system_controller().handle_audio_display(action="set_volume", level=clamped)
        )

    async def get_brightness(
        self,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "system_audio_display",
                {"action": "get_brightness"},
                session_id=session_id,
                personality_id=personality_id,
            )
            return self._from_outcome(
                "get_brightness",
                {"success": t_res.success, "verified": t_res.verified, "output": t_res.output, "data": t_res.data, "error": t_res.error},
            )
        from jarvis.platform.windows_system import get_windows_system_controller

        return self._from_outcome("get_brightness", await get_windows_system_controller().handle_audio_display(action="get_brightness"))

    async def set_brightness(
        self,
        level: int,
        *,
        tool_registry: Any = None,
        session_id: str = "default",
        personality_id: str = "jarvis",
    ) -> PlatformOperationResult:
        clamped = max(0, min(100, int(level)))
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "system_audio_display",
                {"action": "set_brightness", "level": clamped},
                session_id=session_id,
                personality_id=personality_id,
            )
            return self._from_outcome(
                "set_brightness",
                {"success": t_res.success, "verified": t_res.verified, "output": t_res.output, "data": t_res.data, "error": t_res.error},
            )
        from jarvis.platform.windows_system import get_windows_system_controller

        return self._from_outcome(
            "set_brightness",
            await get_windows_system_controller().handle_audio_display(action="set_brightness", level=clamped),
        )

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
        args: Dict[str, Any] = {}
        if filename:
            args["filename"] = filename
        if directory:
            args["directory"] = directory
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "capture_screenshot",
                args,
                session_id=session_id,
                personality_id=personality_id,
                approval_id=approval_id,
            )
            return self._from_outcome(
                "screen_capture",
                {"success": t_res.success, "verified": t_res.verified, "output": t_res.output, "data": t_res.data, "error": t_res.error},
            )
        from jarvis.platform.windows_system import get_windows_system_controller

        return self._from_outcome(
            "screen_capture",
            await get_windows_system_controller().handle_screenshot(
                filename=filename,
                directory=directory,
                authorized_roots=authorized_roots,
            ),
        )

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
        return await self.open_file(
            path,
            authorized_roots=authorized_roots,
            tool_registry=tool_registry,
            session_id=session_id,
            personality_id=personality_id,
            approval_id=approval_id,
        )
