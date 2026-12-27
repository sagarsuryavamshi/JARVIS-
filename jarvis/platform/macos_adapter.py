"""macOS platform adapter wrapping existing native PyObjC/AppleScript/CLI implementations."""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from jarvis.platform.base import BasePlatformAdapter, PlatformOperationResult
from jarvis.platform.detection import PlatformInfo

_MACOS_SUPPORTED_CAPABILITIES = frozenset(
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
        "camera_access",
        "microphone_access",
        "clipboard_access",
        "browser_control",
        "desktop_notifications",
        "system_automation",
    }
)


class MacOSPlatformAdapter(BasePlatformAdapter):
    """Thin macOS adapter reusing Quartz, Vision, AVFoundation, AppleScript, and `jarvis.tools.macos`."""

    os_name = "Darwin"
    os_family = "macos"

    def __init__(self, platform_info: Optional[PlatformInfo] = None) -> None:
        super().__init__(platform_info=platform_info)
        self.os_name = "Darwin"
        self.os_family = "macos"

    def supports_native_automation(self) -> bool:
        return True

    def supports_capability(self, capability: str) -> bool:
        return capability in _MACOS_SUPPORTED_CAPABILITIES

    def is_shift_pressed(self) -> bool:
        try:
            import Quartz

            flags = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateCombinedSessionState)
            return bool(flags & Quartz.kCGEventFlagMaskShift)
        except Exception:
            return False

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

    def check_permission(self, permission: str) -> PlatformOperationResult:
        all_perms = self.check_all_permissions()
        entry = all_perms.get(permission)
        if entry is None:
            return PlatformOperationResult(
                success=False,
                supported=False,
                status="invalid_args",
                platform=self.os_family,
                operation=f"check_permission:{permission}",
                message=f"Unknown macOS permission identifier '{permission}'.",
            )
        granted = bool(entry.get("granted", False))
        st = str(entry.get("status", "unknown"))
        return PlatformOperationResult(
            success=True,
            supported=True,
            status="success" if granted else "permission_denied",
            platform=self.os_family,
            operation=f"check_permission:{permission}",
            message=str(entry.get("reason", "")),
            verified=True,
            requires_permission=None if granted else permission,
            data={"permission": permission, "status": st, "granted": granted},
        )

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

    # --- Thin adapters delegating to existing working `jarvis.tools.macos` & `ToolRegistry` ---

    @staticmethod
    def resolve_application(
        query: str,
        *,
        allow_fuzzy: bool = True,
        refresh_on_miss: bool = True,
        explicit_app_hint: bool = False,
    ) -> Any:
        from jarvis.tools.macos import resolve_macos_app

        return resolve_macos_app(
            query,
            allow_fuzzy=allow_fuzzy,
            refresh_on_miss=refresh_on_miss,
            explicit_app_hint=explicit_app_hint,
        )

    @staticmethod
    def suggest_applications(query: str) -> List[str]:
        from jarvis.tools.macos import suggest_macos_apps

        return suggest_macos_apps(query)

    def _from_tool_result(self, operation: str, t_res: Any) -> PlatformOperationResult:
        err = getattr(t_res, "error", None)
        status: Any = "success" if t_res.success else "error"
        if not t_res.success and err:
            low = str(err).lower()
            if "permission" in low or "approval" in low:
                status = "permission_denied"
            elif "not installed" in low or "unavailable" in low:
                status = "unavailable"
        return PlatformOperationResult(
            success=bool(t_res.success),
            supported=True,
            status=status,
            platform=self.os_family,
            operation=operation,
            message=str(t_res.output),
            verified=bool(getattr(t_res, "verified", False)),
            data=dict(getattr(t_res, "data", {}) or {}),
            error=err,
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
    ) -> PlatformOperationResult:
        act = action if action in ("open", "switch", "minimize") else "open"
        if tool_registry is not None:
            t_res = await tool_registry.execute(
                "manage_application",
                {"action": act, "app_name": app_name},
                session_id=session_id,
                personality_id=personality_id,
                approval_id=approval_id,
            )
            return self._from_tool_result("app_launch", t_res)

        from jarvis.tools.macos import ManageAppArgs, _handle_manage_app
        from jarvis.tools.registry import ToolContext

        t_res = await _handle_manage_app(
            ManageAppArgs(action=act, app_name=app_name),
            ToolContext(session_id=session_id, personality_id=personality_id),
        )
        return self._from_tool_result("app_launch", t_res)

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
            return self._from_tool_result("app_close", t_res)

        return PlatformOperationResult(
            success=False,
            supported=True,
            status="permission_denied",
            platform=self.os_family,
            operation="app_close",
            message="Closing an application requires authorized ToolRegistry & ApprovalManager execution.",
            requires_permission="approval",
            error="ToolRegistry required for confirmation-gated app_close.",
        )

    async def check_app_status(self, app_name: str) -> PlatformOperationResult:
        from jarvis.tools.macos import check_application_availability

        info = await asyncio.to_thread(check_application_availability, app_name)
        installed = bool(info.get("installed"))
        running = bool(info.get("running"))
        msg = (
            f"{info.get('app_name', app_name)} is {'running' if running else 'installed (not running)'}."
            if installed
            else f"Application '{app_name}' is not installed on macOS."
        )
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
            return self._from_tool_result("file_open", t_res)

        from jarvis.tools.macos import OpenItemArgs, _handle_open_item
        from jarvis.tools.registry import ToolContext
        from jarvis.tools.security import default_authorized_roots

        ctx = ToolContext(
            session_id=session_id,
            personality_id=personality_id,
            authorized_roots=list(authorized_roots) if authorized_roots is not None else default_authorized_roots(),
        )
        t_res = await _handle_open_item(OpenItemArgs(target=path, app_name=app_name), ctx)
        return self._from_tool_result("file_open", t_res)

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
            app_name="Finder",
            authorized_roots=authorized_roots,
            tool_registry=tool_registry,
            session_id=session_id,
            personality_id=personality_id,
            approval_id=approval_id,
        )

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
            return self._from_tool_result("get_volume", t_res)
        from jarvis.tools.macos import SystemAudioDisplayArgs, _handle_audio_display
        from jarvis.tools.registry import ToolContext

        t_res = await _handle_audio_display(
            SystemAudioDisplayArgs(action="get_volume"),
            ToolContext(session_id=session_id, personality_id=personality_id),
        )
        return self._from_tool_result("get_volume", t_res)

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
            return self._from_tool_result("set_volume", t_res)
        from jarvis.tools.macos import SystemAudioDisplayArgs, _handle_audio_display
        from jarvis.tools.registry import ToolContext

        t_res = await _handle_audio_display(
            SystemAudioDisplayArgs(action="set_volume", level=clamped),
            ToolContext(session_id=session_id, personality_id=personality_id),
        )
        return self._from_tool_result("set_volume", t_res)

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
            return self._from_tool_result("get_brightness", t_res)
        from jarvis.tools.macos import SystemAudioDisplayArgs, _handle_audio_display
        from jarvis.tools.registry import ToolContext

        t_res = await _handle_audio_display(
            SystemAudioDisplayArgs(action="get_brightness"),
            ToolContext(session_id=session_id, personality_id=personality_id),
        )
        return self._from_tool_result("get_brightness", t_res)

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
            return self._from_tool_result("set_brightness", t_res)
        from jarvis.tools.macos import SystemAudioDisplayArgs, _handle_audio_display
        from jarvis.tools.registry import ToolContext

        t_res = await _handle_audio_display(
            SystemAudioDisplayArgs(action="set_brightness", level=clamped),
            ToolContext(session_id=session_id, personality_id=personality_id),
        )
        return self._from_tool_result("set_brightness", t_res)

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
            return self._from_tool_result("screen_capture", t_res)

        from jarvis.tools.macos import ScreenshotArgs, _handle_screenshot
        from jarvis.tools.registry import ToolContext
        from jarvis.tools.security import default_authorized_roots

        ctx = ToolContext(
            session_id=session_id,
            personality_id=personality_id,
            authorized_roots=list(authorized_roots) if authorized_roots is not None else default_authorized_roots(),
        )
        t_res = await _handle_screenshot(ScreenshotArgs(**args), ctx)
        return self._from_tool_result("screen_capture", t_res)

    async def get_clipboard(self, *, authorized: bool = False) -> PlatformOperationResult:
        if not authorized:
            return PlatformOperationResult(
                success=False,
                supported=True,
                status="permission_denied",
                platform=self.os_family,
                operation="clipboard_get",
                message="Clipboard access requires explicit user authorization.",
                requires_permission="clipboard",
                error="Unauthorized clipboard read.",
            )
        if not shutil.which("pbpaste"):
            return PlatformOperationResult(
                success=False,
                supported=True,
                status="dependency_missing",
                platform=self.os_family,
                operation="clipboard_get",
                message="macOS pbpaste binary not found.",
                error="Missing pbpaste.",
            )
        proc = await asyncio.to_thread(
            subprocess.run, ["pbpaste"], capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            return PlatformOperationResult(
                success=False,
                supported=True,
                status="error",
                platform=self.os_family,
                operation="clipboard_get",
                message=proc.stderr.strip() or "Failed to read clipboard.",
                error=proc.stderr.strip(),
            )
        return PlatformOperationResult(
            success=True,
            supported=True,
            status="success",
            platform=self.os_family,
            operation="clipboard_get",
            message=f"Read {len(proc.stdout)} character(s) from macOS clipboard.",
            verified=True,
            data={"text": proc.stdout, "length": len(proc.stdout)},
        )

    async def set_clipboard(self, text: str, *, authorized: bool = False) -> PlatformOperationResult:
        if not authorized:
            return PlatformOperationResult(
                success=False,
                supported=True,
                status="permission_denied",
                platform=self.os_family,
                operation="clipboard_set",
                message="Modifying the clipboard requires explicit user authorization.",
                requires_permission="clipboard",
                error="Unauthorized clipboard write.",
            )
        if not shutil.which("pbcopy"):
            return PlatformOperationResult(
                success=False,
                supported=True,
                status="dependency_missing",
                platform=self.os_family,
                operation="clipboard_set",
                message="macOS pbcopy binary not found.",
                error="Missing pbcopy.",
            )
        proc = await asyncio.to_thread(
            subprocess.run, ["pbcopy"], input=text, capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            return PlatformOperationResult(
                success=False,
                supported=True,
                status="error",
                platform=self.os_family,
                operation="clipboard_set",
                message=proc.stderr.strip() or "Failed to write clipboard.",
                error=proc.stderr.strip(),
            )
        return PlatformOperationResult(
            success=True,
            supported=True,
            status="success",
            platform=self.os_family,
            operation="clipboard_set",
            message=f"Copied {len(text)} character(s) to macOS clipboard.",
            verified=True,
            data={"length": len(text)},
        )
