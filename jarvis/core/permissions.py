"""Phase 12.8 — Centralized Permission Management, Persistent User Consent, and Privacy Controls."""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from jarvis.platform.adapters import get_platform_adapter
from jarvis.tools.security import BlockedActionError, default_authorized_roots, is_sensitive_path, validate_path

logger = logging.getLogger("jarvis.core.permissions")

PermissionStatusValue = Literal[
    "granted",
    "denied",
    "not_requested",
    "restricted_by_os",
    "disabled_by_user",
    "temporarily_unavailable",
    "requires_system_settings",
    "requires_user_selection",
    "unsupported",
    "unknown",
]

PermissionLevel = Literal["routine", "persistent_preference", "critical"]

FolderAccessLevel = Literal["read_only", "read_write"]

TOOL_PERMISSION_CLASSIFICATION: Dict[str, PermissionLevel] = {
    # Level 1 — Routine Operations
    "manage_application": "routine",
    "open_item": "routine",
    "system_audio_display": "routine",
    "get_system_info": "routine",
    "media_control": "routine",
    "set_timer": "routine",
    "list_timers": "routine",
    "cancel_timer": "routine",
    "web_search": "routine",
    "web_read_page": "routine",
    "manage_memory": "routine",
    # Level 2 — Persistent Feature / Scope Preferences
    "read_file_content": "persistent_preference",
    "search_files": "persistent_preference",
    "manage_file": "persistent_preference",
    "organize_downloads": "persistent_preference",
    "camera_control": "persistent_preference",
    "camera_observe": "persistent_preference",
    "observe_screen": "persistent_preference",
    "capture_screenshot": "persistent_preference",
    "analyze_image_file": "persistent_preference",
    "browser_open": "persistent_preference",
    "browser_read_page": "persistent_preference",
    "browser_search_google": "persistent_preference",
    "browser_get_tabs": "persistent_preference",
    "browser_close_tab": "persistent_preference",
    "browser_interact": "persistent_preference",
    "chrome_tabs": "persistent_preference",
    "youtube_chrome": "persistent_preference",
    "open_system_settings": "routine",
    "open_vscode": "routine",
    # Level 3 — Critical Actions (handled dynamically via RiskLevel.CONFIRMATION_REQUIRED)
    "power_action": "critical",
    "visual_click_target": "critical",
    "window_shortcut": "critical",
}

_SAFE_SETTINGS_PREFIXES: Tuple[str, ...] = (
    "x-apple.systempreferences:",
    "ms-settings:",
)

_BROWSER_TOOLS = frozenset(
    {
        "browser_open",
        "browser_read_page",
        "browser_search_google",
        "browser_get_tabs",
        "browser_close_tab",
        "browser_interact",
        "chrome_tabs",
        "youtube_chrome",
    }
)
_FILE_READ_TOOLS = frozenset({"read_file_content", "search_files", "analyze_image_file"})
_FILE_WRITE_TOOLS = frozenset({"manage_file", "organize_downloads"})
_CRITICAL_FILE_ACTIONS = frozenset({"trash"})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_os_status(raw_status: Any, granted: Optional[bool] = None) -> PermissionStatusValue:
    s = str(raw_status or "").strip().lower()
    if s in ("granted", "allow", "allowed"):
        return "granted"
    if s in ("denied", "deny", "blocked"):
        return "denied"
    if s in ("not_requested", "not_determined"):
        return "not_requested"
    if s in ("restricted", "restricted_by_os", "policy"):
        return "restricted_by_os"
    if s in ("unavailable", "temporarily_unavailable"):
        return "temporarily_unavailable"
    if s in ("unsupported",):
        return "unsupported"
    if s == "unknown":
        return "unknown"
    if granted is True:
        return "granted"
    if granted is False and s:
        return "denied"
    return "unknown"


@dataclass(frozen=True)
class AuthorizedFolderRule:
    path: str
    access: FolderAccessLevel = "read_write"
    label: str = ""
    exists: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PermissionRecord:
    permission_id: str
    label: str
    description: str
    feature: str
    platform: str
    level: PermissionLevel
    os_status: PermissionStatusValue
    user_preference: Optional[bool]
    effective_status: PermissionStatusValue
    effective_allowed: bool
    last_verified_at: str
    available_action: Literal[
        "none",
        "enable_or_disable",
        "request_access",
        "open_system_settings",
        "manage_folders",
        "refresh_status",
    ]
    persistent_supported: bool
    os_confirmation_required: bool
    per_action_approval_required: bool
    settings_url: Optional[str] = None
    preference_key: Optional[str] = None
    can_control_os_directly: bool = False
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PermissionManager:
    """Authoritative backend coordinator separating OS consent, persistent preferences, and critical approvals."""

    def __init__(
        self,
        *,
        settings_store: Optional[Any] = None,
        revoke_callbacks: Optional[Dict[str, Callable[[], Any]]] = None,
        status_cache_ttl_seconds: float = 8.0,
    ) -> None:
        self.settings_store = settings_store
        self._revoke_callbacks: Dict[str, Callable[[], Any]] = dict(revoke_callbacks or {})
        self._cache_ttl_s = max(1.0, float(status_cache_ttl_seconds))
        self._cached_records: Optional[List[PermissionRecord]] = None
        self._cached_at_mono: float = 0.0
        self._inflight_requests: Dict[str, asyncio.Task[Dict[str, Any]]] = {}

    def register_revoke_callback(self, feature_key: str, cb: Callable[[], Any]) -> None:
        self._revoke_callbacks[feature_key] = cb

    def invalidate_cache(self) -> None:
        self._cached_records = None
        self._cached_at_mono = 0.0

    def _prefs_snapshot(self) -> Dict[str, Any]:
        if self.settings_store is None:
            return {
                "voice_enabled": True,
                "camera_enabled": True,
                "screen_understanding_enabled": True,
                "browser_integration_enabled": True,
                "clipboard_enabled": False,
                "notifications_enabled": True,
                "authorized_folders": [],
                "denied_prompt_acknowledged": {},
            }
        cfg = self.settings_store.get()
        priv = cfg.privacy
        notif = cfg.notifications
        return {
            "voice_enabled": bool(getattr(priv, "voice_enabled", True)),
            "camera_enabled": bool(getattr(priv, "camera_enabled", True)),
            "screen_understanding_enabled": bool(getattr(priv, "screen_understanding_enabled", True)),
            "browser_integration_enabled": bool(getattr(priv, "browser_integration_enabled", True)),
            "clipboard_enabled": bool(getattr(priv, "clipboard_enabled", False)),
            "notifications_enabled": bool(getattr(notif, "enabled", True)),
            "authorized_folders": list(getattr(priv, "authorized_folders", []) or []),
            "denied_prompt_acknowledged": dict(getattr(priv, "denied_prompt_acknowledged", {}) or {}),
        }

    def get_authorized_folder_rules(self) -> List[AuthorizedFolderRule]:
        prefs = self._prefs_snapshot()
        raw_folders = prefs["authorized_folders"]
        if raw_folders:
            out: List[AuthorizedFolderRule] = []
            for item in raw_folders:
                if not isinstance(item, dict) or not item.get("path"):
                    continue
                p_raw = str(item["path"]).strip()
                p = Path(p_raw).expanduser()
                access: FolderAccessLevel = (
                    "read_only" if str(item.get("access", "")).lower() == "read_only" else "read_write"
                )
                out.append(
                    AuthorizedFolderRule(
                        path=str(p.resolve() if p.exists() else p),
                        access=access,
                        label=str(item.get("label") or p.name or str(p)),
                        exists=p.exists(),
                    )
                )
            return out

        return [
            AuthorizedFolderRule(
                path=str(r),
                access="read_write",
                label=r.name or str(r),
                exists=r.exists(),
            )
            for r in default_authorized_roots()
        ]

    def get_authorized_roots(self) -> List[Path]:
        return [Path(r.path) for r in self.get_authorized_folder_rules()]

    def validate_folder_access(
        self,
        raw_path: str,
        *,
        access: Literal["read", "write"] = "read",
        must_exist: bool = False,
    ) -> Path:
        """Enforce authorized folder scope, read-only vs read-write separation, and symlink/traversal guards."""
        rules = self.get_authorized_folder_rules()
        roots = [Path(r.path) for r in rules]
        resolved = validate_path(raw_path, authorized_roots=roots, must_exist=must_exist)

        # Explicitly guard JARVIS internal browser profile & OS system dirs even if parent overlaps
        low_s = str(resolved).lower()
        for protected_frag in ("browser_profile", "/system/", "\\windows\\system32"):
            if protected_frag in low_s:
                raise BlockedActionError(f"Access to protected location '{resolved}' is restricted.")

        # Pick most specific matching folder rule (longest resolved prefix)
        matched_rule: Optional[AuthorizedFolderRule] = None
        best_len = -1
        for r in rules:
            rp = Path(r.path).resolve() if Path(r.path).exists() else Path(r.path)
            if resolved == rp or rp in resolved.parents:
                rlen = len(str(rp))
                if rlen > best_len:
                    best_len = rlen
                    matched_rule = r

        if access == "write" and matched_rule is not None and matched_rule.access == "read_only":
            raise BlockedActionError(
                f"Folder '{matched_rule.label}' is authorized as read-only; modifications are blocked."
            )
        return resolved

    def _detect_linux_env_details(self) -> Dict[str, Any]:
        from jarvis.platform.detection import detect_linux_session_metadata
        import shutil

        ds, de = detect_linux_session_metadata()
        audio_srv = "pipewire" if shutil.which("pw-cli") else ("pulseaudio" if shutil.which("pactl") else "alsa")
        return {"display_server": ds, "desktop_environment": de, "audio_server": audio_srv}

    @staticmethod
    def _combine_os_and_pref(
        os_status: PermissionStatusValue,
        user_pref: Optional[bool],
        *,
        unsupported: bool = False,
    ) -> Tuple[PermissionStatusValue, bool]:
        """OS restrictions NEVER get overridden by app prefs; user disablement ALWAYS stays off."""
        if unsupported or os_status == "unsupported":
            return "unsupported", False
        if os_status in ("denied", "restricted_by_os", "temporarily_unavailable"):
            return os_status, False
        if user_pref is False:
            return "disabled_by_user", False
        if os_status == "not_requested":
            return "requires_system_settings", False
        if os_status == "unknown":
            # Never claim granted when OS state is genuinely unknown
            return "unknown", False
        return "granted", True

    def inspect_all(self, *, force_refresh: bool = False) -> List[PermissionRecord]:
        """Silent read-only cross-platform permission snapshot (never activates camera/mic/screen)."""
        now_m = time.monotonic()
        if not force_refresh and self._cached_records is not None and (now_m - self._cached_at_mono) <= self._cache_ttl_s:
            return list(self._cached_records)

        adapter = get_platform_adapter()
        os_family = adapter.os_family
        os_name = adapter.os_name
        prefs = self._prefs_snapshot()
        now_iso = _utc_now_iso()

        raw_perms = adapter.check_all_permissions() if hasattr(adapter, "check_all_permissions") else {}
        lin_meta = self._detect_linux_env_details() if os_family == "linux" else {}

        def _entry(key: str) -> Dict[str, Any]:
            v = raw_perms.get(key)
            return v if isinstance(v, dict) else {}

        records: List[PermissionRecord] = []

        # 1. Microphone / Voice
        mic_raw = _entry("microphone")
        mic_os = _normalize_os_status(mic_raw.get("status"), mic_raw.get("granted"))
        mic_eff, mic_ok = self._combine_os_and_pref(mic_os, prefs["voice_enabled"])
        records.append(
            PermissionRecord(
                permission_id="microphone",
                label="Microphone & Voice Mode",
                description="Local wake-word standby, speech recognition, and speaker verification.",
                feature="voice",
                platform=os_name,
                level="persistent_preference",
                os_status=mic_os,
                user_preference=prefs["voice_enabled"],
                effective_status=mic_eff,
                effective_allowed=mic_ok,
                last_verified_at=now_iso,
                available_action="open_system_settings" if mic_os in ("denied", "not_requested") else "enable_or_disable",
                persistent_supported=True,
                os_confirmation_required=(os_family in ("macos", "windows")),
                per_action_approval_required=False,
                settings_url=mic_raw.get("settings_url")
                or ("ms-settings:privacy-microphone" if os_family == "windows" else "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone" if os_family == "macos" else None),
                preference_key="voice_enabled",
                note=(f"Audio server: {lin_meta.get('audio_server')}" if os_family == "linux" else ""),
            )
        )

        # 2. Camera
        cam_raw = _entry("camera")
        cam_os = _normalize_os_status(cam_raw.get("status"), cam_raw.get("granted"))
        cam_eff, cam_ok = self._combine_os_and_pref(cam_os, prefs["camera_enabled"])
        records.append(
            PermissionRecord(
                permission_id="camera",
                label="Camera",
                description="Activated only on explicit visual requests; immediately released after capture.",
                feature="vision.camera",
                platform=os_name,
                level="persistent_preference",
                os_status=cam_os,
                user_preference=prefs["camera_enabled"],
                effective_status=cam_eff,
                effective_allowed=cam_ok,
                last_verified_at=now_iso,
                available_action="open_system_settings" if cam_os in ("denied", "not_requested") else "enable_or_disable",
                persistent_supported=True,
                os_confirmation_required=(os_family in ("macos", "windows")),
                per_action_approval_required=False,
                settings_url=cam_raw.get("settings_url")
                or ("ms-settings:privacy-webcam" if os_family == "windows" else "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera" if os_family == "macos" else None),
                preference_key="camera_enabled",
                note="Requires an explicit user instruction per camera session.",
            )
        )

        # 3. Screen Capture
        scr_raw = _entry("screen_recording")
        scr_os = _normalize_os_status(scr_raw.get("status"), scr_raw.get("granted"))
        scr_eff, scr_ok = self._combine_os_and_pref(scr_os, prefs["screen_understanding_enabled"])
        records.append(
            PermissionRecord(
                permission_id="screen_recording",
                label="Screen Capture & Understanding",
                description="Captures only the requested window, display, or region on explicit ask.",
                feature="vision.screen",
                platform=os_name,
                level="persistent_preference",
                os_status=scr_os,
                user_preference=prefs["screen_understanding_enabled"],
                effective_status=scr_eff,
                effective_allowed=scr_ok,
                last_verified_at=now_iso,
                available_action="open_system_settings" if scr_os in ("denied", "not_requested") else "enable_or_disable",
                persistent_supported=True,
                os_confirmation_required=(os_family == "macos"),
                per_action_approval_required=False,
                settings_url="x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture" if os_family == "macos" else None,
                preference_key="screen_understanding_enabled",
                note=(f"Linux session: {lin_meta.get('display_server')}" if os_family == "linux" else ""),
            )
        )

        # 4. Accessibility
        ax_raw = _entry("accessibility")
        ax_os = "unsupported" if os_family == "linux" else ("not_requested" if os_family == "windows" else _normalize_os_status(ax_raw.get("status"), ax_raw.get("granted")))
        ax_eff, ax_ok = self._combine_os_and_pref(ax_os, True, unsupported=(os_family == "linux"))
        records.append(
            PermissionRecord(
                permission_id="accessibility",
                label="Accessibility & Window Control",
                description="Shift-key voice interruption and authorized window/UI focus controls.",
                feature="system.accessibility",
                platform=os_name,
                level="persistent_preference",
                os_status=ax_os,
                user_preference=None,
                effective_status=ax_eff,
                effective_allowed=ax_ok,
                last_verified_at=now_iso,
                available_action="open_system_settings" if os_family == "macos" else ("none" if os_family == "linux" else "refresh_status"),
                persistent_supported=(os_family == "macos"),
                os_confirmation_required=(os_family == "macos"),
                per_action_approval_required=False,
                settings_url="x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility" if os_family == "macos" else None,
                note="Controlled directly by macOS Privacy & Security." if os_family == "macos" else "",
            )
        )

        # 5. Application Automation
        aut_raw = _entry("automation")
        aut_os: PermissionStatusValue = (
            "unknown"
            if os_family == "macos"
            else ("granted" if os_family == "windows" else "unsupported")
        )
        aut_eff: PermissionStatusValue = aut_os
        records.append(
            PermissionRecord(
                permission_id="automation",
                label="Application Automation",
                description="Apple Events / native app actions for authorized local apps (never elevates privileges).",
                feature="system.automation",
                platform=os_name,
                level="persistent_preference",
                os_status=aut_os,
                user_preference=True if os_family != "linux" else None,
                effective_status=aut_eff,
                effective_allowed=(os_family == "windows"),
                last_verified_at=now_iso,
                available_action="open_system_settings" if os_family == "macos" else "none",
                persistent_supported=(os_family in ("macos", "windows")),
                os_confirmation_required=(os_family == "macos"),
                per_action_approval_required=False,
                settings_url="x-apple.systempreferences:com.apple.preference.security?Privacy_Automation" if os_family == "macos" else None,
                note=str(aut_raw.get("reason") or "Verified by macOS on first target app automation."),
            )
        )

        # 6. Files & Selected Folders
        rules = self.get_authorized_folder_rules()
        folder_eff: PermissionStatusValue = "granted" if rules else "requires_user_selection"
        records.append(
            PermissionRecord(
                permission_id="files_and_folders",
                label="Files & Authorized Folders",
                description="Scoped access to selected user directories (Documents, Downloads, Desktop, or custom paths).",
                feature="files",
                platform=os_name,
                level="persistent_preference",
                os_status="granted" if rules else "requires_user_selection",
                user_preference=bool(rules),
                effective_status=folder_eff,
                effective_allowed=bool(rules),
                last_verified_at=now_iso,
                available_action="manage_folders",
                persistent_supported=True,
                os_confirmation_required=(os_family == "macos"),
                per_action_approval_required=True,
                note="Reading does not grant overwrite/trash permission; destructive ops always ask confirmation.",
            )
        )

        # 7. Browser Integration
        br_pref = prefs["browser_integration_enabled"]
        records.append(
            PermissionRecord(
                permission_id="browser_integration",
                label="Browser Integration",
                description="Managed isolated research browser and optional opt-in active tab metadata.",
                feature="browser",
                platform=os_name,
                level="persistent_preference",
                os_status="granted",
                user_preference=br_pref,
                effective_status="granted" if br_pref else "disabled_by_user",
                effective_allowed=br_pref,
                last_verified_at=now_iso,
                available_action="enable_or_disable",
                persistent_supported=True,
                os_confirmation_required=False,
                per_action_approval_required=False,
                preference_key="browser_integration_enabled",
            )
        )

        # 8. Notifications
        not_pref = prefs["notifications_enabled"]
        records.append(
            PermissionRecord(
                permission_id="notifications",
                label="Desktop Notifications",
                description="Alerts for completed timers, task completions, disconnections, and approval prompts.",
                feature="notifications",
                platform=os_name,
                level="persistent_preference",
                os_status="granted" if os_family in ("macos", "windows") else "unknown",
                user_preference=not_pref,
                effective_status=("granted" if os_family in ("macos", "windows") else "unknown") if not_pref else "disabled_by_user",
                effective_allowed=bool(not_pref and os_family in ("macos", "windows")),
                last_verified_at=now_iso,
                available_action="enable_or_disable",
                persistent_supported=True,
                os_confirmation_required=(os_family == "macos"),
                per_action_approval_required=False,
                preference_key="notifications_enabled",
            )
        )

        # 9. Clipboard
        clip_pref = prefs["clipboard_enabled"]
        records.append(
            PermissionRecord(
                permission_id="clipboard",
                label="Clipboard Access",
                description="Explicitly authorized clipboard read/write transfers only; disabled by default.",
                feature="clipboard",
                platform=os_name,
                level="persistent_preference",
                os_status="granted" if os_family == "macos" else "unsupported",
                user_preference=clip_pref,
                effective_status=("unsupported" if os_family != "macos" else ("granted" if clip_pref else "disabled_by_user")),
                effective_allowed=bool(clip_pref and os_family == "macos"),
                last_verified_at=now_iso,
                available_action="enable_or_disable" if os_family == "macos" else "none",
                persistent_supported=(os_family == "macos"),
                os_confirmation_required=False,
                per_action_approval_required=True,
                preference_key="clipboard_enabled",
            )
        )

        # 10. System Controls (Routine Level 1)
        records.append(
            PermissionRecord(
                permission_id="system_controls",
                label="Routine System Controls",
                description="Volume, brightness, battery info, timers, and opening regular installed applications.",
                feature="system.routine",
                platform=os_name,
                level="routine",
                os_status="granted" if os_family in ("macos", "windows") else "unsupported",
                user_preference=True,
                effective_status="granted" if os_family in ("macos", "windows") else "unsupported",
                effective_allowed=os_family in ("macos", "windows"),
                last_verified_at=now_iso,
                available_action="none",
                persistent_supported=True,
                os_confirmation_required=False,
                per_action_approval_required=False,
                note="Destructive/power actions (shutdown, restart, trash, overwrite) still require explicit approval.",
            )
        )

        self._cached_records = records
        self._cached_at_mono = now_m
        return list(records)

    async def request_permission(self, permission_id: str) -> Dict[str, Any]:
        """Single-flight deduplicated user-initiated permission check / settings guidance."""
        pid = permission_id.strip().lower()
        existing = self._inflight_requests.get(pid)
        if existing is not None and not existing.done():
            return await existing

        async def _run() -> Dict[str, Any]:
            records = {r.permission_id: r for r in self.inspect_all(force_refresh=True)}
            rec = records.get(pid)
            if rec is None:
                return {"ok": False, "permission_id": pid, "status": "unknown", "message": f"Unknown permission '{pid}'."}
            if rec.os_status == "denied":
                if self.settings_store is not None:
                    cur = self._prefs_snapshot()["denied_prompt_acknowledged"]
                    cur[pid] = _utc_now_iso()
                    await self.settings_store.patch({"privacy": {"denied_prompt_acknowledged": cur}})
                return {
                    "ok": False,
                    "permission_id": pid,
                    "status": "denied",
                    "settings_url": rec.settings_url,
                    "message": (
                        f"{rec.label} is denied in OS settings. Open system privacy settings to allow access."
                    ),
                }
            return {
                "ok": rec.effective_allowed,
                "permission_id": pid,
                "status": rec.effective_status,
                "settings_url": rec.settings_url,
                "record": rec.to_dict(),
            }

        task = asyncio.create_task(_run())
        self._inflight_requests[pid] = task
        try:
            return await task
        finally:
            self._inflight_requests.pop(pid, None)

    async def set_feature_preference(self, preference_key: str, enabled: bool) -> Dict[str, Any]:
        """Immediately persist an app-level feature toggle and stop live devices if revoked."""
        valid_privacy = {
            "voice_enabled",
            "camera_enabled",
            "screen_understanding_enabled",
            "browser_integration_enabled",
            "clipboard_enabled",
        }
        if preference_key == "notifications_enabled" and self.settings_store is not None:
            await self.settings_store.patch({"notifications": {"enabled": bool(enabled)}})
        elif preference_key in valid_privacy and self.settings_store is not None:
            await self.settings_store.patch({"privacy": {preference_key: bool(enabled)}})
        else:
            return {"ok": False, "message": f"Unsupported feature permission key '{preference_key}'."}

        self.invalidate_cache()
        if not enabled:
            cb = self._revoke_callbacks.get(preference_key)
            if cb is not None:
                try:
                    res = cb()
                    if asyncio.iscoroutine(res):
                        await res
                except Exception as exc:
                    logger.debug("Feature revocation callback failed for %s: %s", preference_key, exc)

        return {
            "ok": True,
            "preference_key": preference_key,
            "enabled": bool(enabled),
            "permissions": [r.to_dict() for r in self.inspect_all(force_refresh=True)],
        }

    async def add_authorized_folder(
        self,
        raw_path: str,
        *,
        access: FolderAccessLevel = "read_write",
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        p = Path(raw_path).expanduser().resolve()
        if is_sensitive_path(p):
            raise BlockedActionError(f"Cannot authorize sensitive location '{p}'.")
        if str(p) in ("/", "C:\\", "C:/"):
            raise BlockedActionError("Refusing to authorize unrestricted root drive access.")
        if not p.exists() or not p.is_dir():
            raise BlockedActionError(f"Folder does not exist: {p}")

        cur_rules = self.get_authorized_folder_rules()
        updated = [
            {"path": r.path, "access": r.access, "label": r.label}
            for r in cur_rules
            if Path(r.path) != p
        ]
        updated.append(
            {
                "path": str(p),
                "access": "read_only" if access == "read_only" else "read_write",
                "label": (label or p.name or str(p))[:80],
            }
        )
        if self.settings_store is not None:
            await self.settings_store.patch({"privacy": {"authorized_folders": updated}})
        self.invalidate_cache()
        return {"ok": True, "folders": [r.to_dict() for r in self.get_authorized_folder_rules()]}

    async def remove_authorized_folder(self, raw_path: str) -> Dict[str, Any]:
        target = Path(raw_path).expanduser().resolve()
        cur_rules = self.get_authorized_folder_rules()
        remaining = [
            {"path": r.path, "access": r.access, "label": r.label}
            for r in cur_rules
            if Path(r.path) != target
        ]
        if self.settings_store is not None:
            await self.settings_store.patch({"privacy": {"authorized_folders": remaining}})
        self.invalidate_cache()
        return {"ok": True, "folders": [r.to_dict() for r in self.get_authorized_folder_rules()]}

    def authorize_tool_call(self, tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        """Authoritative backend check uniting OS permissions, user preferences, and folder scope."""
        records = {r.permission_id: r for r in self.inspect_all()}

        if tool_name in ("camera_control", "camera_observe"):
            rec = records.get("camera")
            if rec and not rec.effective_allowed:
                if rec.os_status in ("denied", "restricted_by_os"):
                    return False, "Camera permission is denied by the operating system. Enable it in System Privacy Settings."
                return False, "Camera access is disabled in JARVIS Privacy & Permissions."

        if tool_name in ("observe_screen",):
            rec = records.get("screen_recording")
            if rec and not rec.effective_allowed:
                if rec.os_status in ("denied", "restricted_by_os"):
                    return False, "Screen capture permission is denied by the operating system."
                return False, "Screen understanding is disabled in JARVIS Privacy & Permissions."

        if tool_name in _BROWSER_TOOLS:
            rec = records.get("browser_integration")
            if rec and not rec.effective_allowed:
                return False, "Browser integration is disabled in JARVIS Privacy & Permissions."

        if tool_name in _FILE_READ_TOOLS or tool_name in _FILE_WRITE_TOOLS:
            raw_p = arguments.get("path") or arguments.get("directory")
            if raw_p:
                needed: Literal["read", "write"] = "write" if tool_name in _FILE_WRITE_TOOLS else "read"
                self.validate_folder_access(str(raw_p), access=needed)
            dest_p = arguments.get("destination")
            if dest_p:
                self.validate_folder_access(str(dest_p), access="write")

        return True, None

    def open_system_settings(self, permission_id: str) -> Dict[str, Any]:
        """Open validated OS privacy settings URI without requesting elevation or modifying OS consent."""
        rec = next((r for r in self.inspect_all() if r.permission_id == permission_id), None)
        url = rec.settings_url if rec else None
        if not url or not url.startswith(_SAFE_SETTINGS_PREFIXES):
            return {"opened": False, "url": None, "message": "No direct system settings URI available on this OS."}
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["/usr/bin/open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return {"opened": True, "url": url}
            if sys.platform == "win32":
                os.startfile(url)  # type: ignore[attr-defined]
                return {"opened": True, "url": url}
        except Exception as exc:
            return {"opened": False, "url": url, "message": str(exc)}
        return {"opened": False, "url": url, "message": "Direct OS settings launch requires macOS or Windows."}

    def get_onboarding_permission_summary(self) -> Dict[str, Any]:
        """Phase 13 onboarding foundation: essential vs optional permissions without auto-launching prompts."""
        records = self.inspect_all()
        essential_ids = {"files_and_folders"}
        optional_ids = {"microphone", "camera", "screen_recording", "accessibility", "browser_integration", "notifications"}

        essential: List[Dict[str, Any]] = []
        optional: List[Dict[str, Any]] = []
        granted: List[str] = []
        missing: List[str] = []
        denied: List[str] = []
        restrictions: List[str] = []
        settings_links: Dict[str, str] = {}

        for r in records:
            item = r.to_dict()
            if r.permission_id in essential_ids:
                essential.append(item)
            elif r.permission_id in optional_ids:
                optional.append(item)
            if r.effective_allowed:
                granted.append(r.permission_id)
            elif r.os_status == "denied":
                denied.append(r.permission_id)
            elif r.effective_status in ("requires_system_settings", "requires_user_selection", "not_requested"):
                missing.append(r.permission_id)
            elif r.effective_status in ("unsupported", "restricted_by_os"):
                restrictions.append(f"{r.label}: {r.effective_status}")
            if r.settings_url:
                settings_links[r.permission_id] = r.settings_url

        return {
            "essential": essential,
            "optional": optional,
            "granted": granted,
            "missing": missing,
            "denied": denied,
            "platform_restrictions": restrictions,
            "settings_links": settings_links,
            "supported_actions": [
                "enable_voice",
                "enable_camera",
                "enable_screen",
                "select_folders",
                "enable_browser",
                "skip_optional",
                "text_only_mode",
                "configure_later",
            ],
        }
