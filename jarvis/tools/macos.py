"""Native macOS automation tools (AppleScript, PyObjC/Quartz, and macOS utilities)."""

from __future__ import annotations

import asyncio
import difflib
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import psutil
from pydantic import BaseModel, Field

from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import BlockedActionError, RiskLevel, validate_path


@dataclass(frozen=True)
class InstalledApp:
    """Metadata describing a locally installed desktop application bundle."""

    name: str
    path: Path
    bundle_id: str = ""
    display_name: str = ""
    bundle_name: str = ""
    priority: int = 0


_APP_CACHE: List[InstalledApp] = []
_APP_CACHE_TS: float = 0.0
_APP_CACHE_TTL_SECONDS = 30.0
_SPOTLIGHT_DONE = False

_APP_ALIAS_MAP: Dict[str, List[str]] = {
    "vscode": ["Visual Studio Code"],
    "vs code": ["Visual Studio Code"],
    "code": ["Visual Studio Code"],
    "visual studio": ["Visual Studio Code"],
    "chrome": ["Google Chrome"],
    "google corom": ["Google Chrome"],
    "corom": ["Google Chrome"],
    "settings": ["System Settings"],
    "system settings": ["System Settings"],
    "system preferences": ["System Settings"],
    "preferences": ["System Settings"],
    "app store": ["App Store"],
    "appstore": ["App Store"],
    "apple store": ["App Store"],
    "mac app store": ["App Store"],
    "notes": ["Notes"],
    "nodes": ["Notes"],
    "apple notes": ["Notes"],
    "music": ["Music"],
    "apple music": ["Music"],
    "itunes": ["Music"],
    "messages": ["Messages"],
    "imessage": ["Messages"],
    "finder": ["Finder"],
    "terminal": ["Terminal"],
    "iterm": ["iTerm", "iTerm2"],
    "iterm2": ["iTerm", "iTerm2"],
    "activity monitor": ["Activity Monitor"],
    "task manager": ["Activity Monitor"],
    "photo booth": ["Photo Booth"],
    "photobooth": ["Photo Booth"],
    "quicktime": ["QuickTime Player"],
    "quick time": ["QuickTime Player"],
    "calc": ["Calculator"],
    "calculator": ["Calculator"],
    "calendar": ["Calendar"],
    "mail": ["Mail"],
    "maps": ["Maps"],
    "photos": ["Photos"],
    "preview": ["Preview"],
    "safari": ["Safari"],
    "reminders": ["Reminders"],
    "shortcuts": ["Shortcuts"],
    "facetime": ["FaceTime"],
    "freeform": ["Freeform"],
    "passwords": ["Passwords"],
    "textedit": ["TextEdit"],
    "text edit": ["TextEdit"],
    "garageband": ["GarageBand"],
    "imovie": ["iMovie"],
    "keynote": ["Keynote", "Keynote Creator Studio"],
    "numbers": ["Numbers", "Numbers Creator Studio"],
    "pages": ["Pages", "Pages Creator Studio"],
    "spotify": ["Spotify"],
    "sportify": ["Spotify"],
    "antigravity": ["Antigravity", "Antigravity IDE"],
    "antigravity ide": ["Antigravity IDE", "Antigravity"],
    "android studio": ["Android Studio"],
    "blender": ["Blender"],
    "docker": ["Docker"],
    "vlc": ["VLC"],
    "claude": ["Claude"],
    "chatgpt": ["ChatGPT"],
    "ollama": ["Ollama"],
    "cisco packet tracer": ["Cisco Packet Tracer", "Cisco Packet Tracer 9.0.1"],
    "packet tracer": ["Cisco Packet Tracer", "Cisco Packet Tracer 9.0.1"],
    "whatsapp": ["WhatsApp"],
    "telegram": ["Telegram"],
    "discord": ["Discord"],
    "slack": ["Slack"],
    "zoom": ["zoom.us", "Zoom"],
    "obsidian": ["Obsidian"],
    "notion": ["Notion"],
    "word": ["Microsoft Word"],
    "excel": ["Microsoft Excel"],
    "powerpoint": ["Microsoft PowerPoint"],
}

_NOISE_WRAPPER_RE = re.compile(
    r"^(?:the|my|an?)\s+|\s+(?:app|application|program|software)$",
    re.IGNORECASE,
)


def _normalize_app_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _clean_app_query(query: str) -> str:
    cleaned = query.strip().strip("\"'`.,!?")
    cleaned = re.sub(
        r"\s+(?:for me|on my mac(?:book)?|in my laptop|please|now)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    for _ in range(2):
        nxt = _NOISE_WRAPPER_RE.sub("", cleaned).strip()
        if nxt == cleaned:
            break
        cleaned = nxt
    return cleaned


def _read_app_metadata(bundle_path: Path, *, priority: int = 0) -> Optional[InstalledApp]:
    if not bundle_path.is_dir() or bundle_path.suffix.lower() != ".app":
        return None
    if bundle_path.name == "SettingsPlaceholder.app":
        return None
    stem = bundle_path.stem
    bundle_id = ""
    display_name = ""
    bundle_name = ""
    plist_path = bundle_path / "Contents" / "Info.plist"
    if plist_path.is_file():
        try:
            info = plistlib.loads(plist_path.read_bytes())
            if isinstance(info, dict):
                bundle_id = str(info.get("CFBundleIdentifier") or "")
                display_name = str(info.get("CFBundleDisplayName") or "")
                bundle_name = str(info.get("CFBundleName") or "")
        except Exception:
            pass
    return InstalledApp(
        name=stem,
        path=bundle_path,
        bundle_id=bundle_id,
        display_name=display_name,
        bundle_name=bundle_name,
        priority=priority,
    )


def _is_ignored_spotlight_app(path_str: str) -> bool:
    low = path_str.lower()
    if ".app/contents/" in low:
        return True
    if any(seg in low for seg in ("/target/", "/node_modules/", "/.venv/", "/privateframeworks/")):
        return True
    if path_str.endswith("SettingsPlaceholder.app"):
        return True
    if "/system/library/coreservices/" in low:
        if not (
            path_str == "/System/Library/CoreServices/Finder.app"
            or "/system/library/coreservices/applications/" in low
        ):
            return True
    return False


def _scan_macos_apps(*, include_spotlight: bool = False) -> List[InstalledApp]:
    if platform.system() != "Darwin":
        return []

    found_by_path: Dict[Path, InstalledApp] = {}

    def _add(p: Path, prio: int) -> None:
        resolved = p
        if resolved in found_by_path:
            return
        meta = _read_app_metadata(resolved, priority=prio)
        if meta is not None:
            found_by_path[resolved] = meta

    root_specs: List[Tuple[Path, int, bool]] = [
        (Path("/Applications"), 10, True),
        (Path("/System/Applications"), 10, True),
        (Path("/System/Applications/Utilities"), 8, False),
        (Path("/Applications/Utilities"), 8, False),
        (Path.home() / "Applications", 9, True),
        (Path("/System/Library/CoreServices/Applications"), 6, False),
    ]
    finder_path = Path("/System/Library/CoreServices/Finder.app")
    if finder_path.is_dir():
        _add(finder_path, 9)

    for root, prio, recurse_one_level in root_specs:
        try:
            if not root.is_dir():
                continue
            entries = list(root.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.suffix.lower() == ".app" and entry.is_dir():
                _add(entry, prio)
            elif recurse_one_level and entry.is_dir() and not entry.name.startswith("."):
                try:
                    for sub in entry.iterdir():
                        if sub.suffix.lower() == ".app" and sub.is_dir():
                            _add(sub, prio - 1)
                except OSError:
                    continue

    if include_spotlight:
        try:
            md = subprocess.run(
                ["mdfind", "kMDItemContentType == 'com.apple.application-bundle'"],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            if md.returncode == 0:
                for line in md.stdout.splitlines():
                    p_str = line.strip()
                    if not p_str or _is_ignored_spotlight_app(p_str):
                        continue
                    _add(Path(p_str), 3)
        except Exception:
            pass

    return sorted(found_by_path.values(), key=lambda a: (-a.priority, a.name.lower()))


def discover_installed_apps(*, force_refresh: bool = False, include_spotlight: bool = False) -> List[InstalledApp]:
    """Return cached list of installed macOS `.app` bundles."""
    global _APP_CACHE, _APP_CACHE_TS, _SPOTLIGHT_DONE
    now = time.monotonic()
    stale = force_refresh or not _APP_CACHE or (now - _APP_CACHE_TS) > _APP_CACHE_TTL_SECONDS
    need_spotlight = include_spotlight and not _SPOTLIGHT_DONE
    if stale or need_spotlight:
        _APP_CACHE = _scan_macos_apps(include_spotlight=include_spotlight or _SPOTLIGHT_DONE)
        _APP_CACHE_TS = now
        if include_spotlight:
            _SPOTLIGHT_DONE = True
    return list(_APP_CACHE)


def _candidate_labels(app: InstalledApp) -> List[str]:
    labels = [app.name]
    if app.display_name and app.display_name not in labels:
        labels.append(app.display_name)
    if app.bundle_name and app.bundle_name not in labels:
        labels.append(app.bundle_name)
    return labels


def _match_apps_score(query_terms: Sequence[str], app: InstalledApp, *, allow_fuzzy: bool, min_fuzzy: float) -> float:
    best = 0.0
    for raw_q in query_terms:
        q_low = raw_q.lower().strip()
        q_norm = _normalize_app_key(raw_q)
        if not q_norm:
            continue
        for idx, label in enumerate(_candidate_labels(app)):
            l_low = label.lower().strip()
            l_norm = _normalize_app_key(label)
            label_bias = 0.0 if idx == 0 else -0.005
            if q_low == l_low:
                best = max(best, 1.0 + label_bias)
            elif q_norm == l_norm:
                best = max(best, 0.98 + label_bias)
            elif l_low.startswith(q_low + " ") or l_low.startswith(q_low + "."):
                best = max(best, 0.94 + label_bias)
            elif q_low in l_low and len(q_norm) >= 4:
                best = max(best, 0.89 + label_bias)
            elif allow_fuzzy and len(q_norm) >= 4 and len(l_norm) >= 4:
                ratio = difflib.SequenceMatcher(None, q_norm, l_norm).ratio()
                if ratio >= min_fuzzy:
                    best = max(best, ratio * 0.86 + label_bias)
    if best > 0.0:
        # Slight preference for higher-priority / non-versioned primary bundles
        best += min(0.02, max(0, app.priority) * 0.002)
    return best


def resolve_macos_app(
    query: str,
    *,
    allow_fuzzy: bool = True,
    refresh_on_miss: bool = True,
    explicit_app_hint: bool = False,
) -> Optional[InstalledApp]:
    """Resolve a spoken or typed application name to an installed macOS `.app` bundle."""
    cleaned = _clean_app_query(query)
    if not cleaned:
        return None

    low = cleaned.lower()
    search_terms: List[str] = [cleaned]
    if low in _APP_ALIAS_MAP:
        search_terms.extend(_APP_ALIAS_MAP[low])
    else:
        norm = _normalize_app_key(cleaned)
        for alias_k, targets in _APP_ALIAS_MAP.items():
            if _normalize_app_key(alias_k) == norm:
                search_terms.extend(targets)

    min_fuzzy = 0.78 if explicit_app_hint else 0.82

    def _pick(apps: List[InstalledApp]) -> Optional[InstalledApp]:
        best_app: Optional[InstalledApp] = None
        best_score = 0.0
        for app in apps:
            score = _match_apps_score(search_terms, app, allow_fuzzy=allow_fuzzy, min_fuzzy=min_fuzzy)
            if score > best_score:
                best_score = score
                best_app = app
        return best_app

    apps = discover_installed_apps()
    match = _pick(apps)
    if match is None and refresh_on_miss:
        apps = discover_installed_apps(force_refresh=True, include_spotlight=True)
        match = _pick(apps)
    return match


def suggest_macos_apps(query: str, limit: int = 3) -> List[str]:
    """Return closest installed macOS application names for error hints."""
    cleaned = _clean_app_query(query)
    if not cleaned:
        return []
    q_norm = _normalize_app_key(cleaned)
    scored: List[Tuple[float, str]] = []
    for app in discover_installed_apps():
        l_norm = _normalize_app_key(app.name)
        if not l_norm:
            continue
        ratio = difflib.SequenceMatcher(None, q_norm, l_norm).ratio()
        if q_norm and (q_norm in l_norm or ratio >= 0.45):
            scored.append((ratio, app.name))
    scored.sort(key=lambda pair: (-pair[0], pair[1].lower()))
    return [name for _, name in scored[:limit]]


def _is_app_running_native(app: Optional[InstalledApp], fallback_name: str) -> Optional[bool]:
    """Check running applications using AppKit NSWorkspace (zero AppleEvents permission needed)."""
    try:
        from AppKit import NSWorkspace
    except Exception:
        return None
    try:
        running = NSWorkspace.sharedWorkspace().runningApplications()
        target_bid = app.bundle_id if app else ""
        target_path = str(app.path) if app else ""
        target_names = {_normalize_app_key(fallback_name)}
        if app is not None:
            for lbl in _candidate_labels(app):
                target_names.add(_normalize_app_key(lbl))
        for proc in running:
            if target_bid and proc.bundleIdentifier() == target_bid:
                return True
            b_url = proc.bundleURL()
            if target_path and b_url is not None and str(b_url.path()) == target_path:
                return True
            loc = proc.localizedName()
            if loc and _normalize_app_key(str(loc)) in target_names:
                return True
        return False
    except Exception:
        return None


def check_application_availability(app_name: str) -> Dict[str, Any]:
    """Read-only check verifying if a macOS app is installed and currently running without launching it."""
    raw = (app_name or "").strip().replace('"', "")
    if not raw:
        return {"installed": False, "running": False, "app_name": "", "bundle_id": "", "path": "", "suggestions": []}
    resolved_app = resolve_macos_app(raw)
    cleaned = resolved_app.name if resolved_app is not None else (_clean_app_query(raw) or raw)
    installed = resolved_app is not None
    running = bool(_is_app_running_native(resolved_app, cleaned)) if installed else False
    suggestions = [] if installed else suggest_macos_apps(raw)
    return {
        "installed": installed,
        "running": running,
        "app_name": cleaned,
        "bundle_id": resolved_app.bundle_id if resolved_app else "",
        "path": str(resolved_app.path) if resolved_app else "",
        "suggestions": suggestions,
    }


async def _run_exec(cmd: List[str], timeout: float = 15.0) -> subprocess.CompletedProcess:
    return await asyncio.to_thread(
        subprocess.run,
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


async def _run_applescript(script: str, timeout: float = 10.0) -> subprocess.CompletedProcess:
    return await _run_exec(["osascript", "-e", script], timeout=timeout)


def _format_macos_perm_hint(stderr: str) -> str:
    low = stderr.lower()
    if "not allowed" in low or "assistive" in low or "1002" in low:
        return (
            f"{stderr.strip()} — Grant Accessibility/Automation permission in "
            "System Settings > Privacy & Security."
        )
    if "not authorized" in low or "1743" in low:
        return (
            f"{stderr.strip()} — Grant Automation permission in "
            "System Settings > Privacy & Security > Automation."
        )
    return stderr.strip()


# --- Schemas ---


class ManageAppArgs(BaseModel):
    action: Literal[
        "open",
        "close",
        "switch",
        "minimize",
        "maximize",
        "restore",
        "list",
        "list_installed",
        "check_available",
    ]
    app_name: Optional[str] = Field(default=None, max_length=100)
    new_window: bool = False


class OpenItemArgs(BaseModel):
    target: str = Field(..., min_length=1, max_length=1000)
    app_name: Optional[str] = Field(default=None, max_length=100)
    reveal_in_folder: bool = False


class SystemAudioDisplayArgs(BaseModel):
    action: Literal[
        "get_volume",
        "set_volume",
        "volume_up",
        "volume_down",
        "mute",
        "unmute",
        "get_brightness",
        "set_brightness",
        "brightness_up",
        "brightness_down",
    ]
    level: Optional[int] = Field(default=None, ge=0, le=100)
    monitor_target: Optional[str] = Field(default=None, max_length=120)


class SystemInfoArgs(BaseModel):
    include_processes: bool = False
    focus: Optional[
        Literal["battery", "all", "processor", "memory", "ram", "gpu", "acceleration", "ollama", "storage", "hardware"]
    ] = None


class MediaControlArgs(BaseModel):
    action: Literal["play", "pause", "play_pause", "next", "previous", "play_song", "list_songs"]
    app_name: Optional[str] = Field(default=None, max_length=100)
    query: Optional[str] = Field(default=None, max_length=200)


class WindowShortcutArgs(BaseModel):
    action: Literal["minimize_front", "zoom_front", "hide_front", "shortcut"]
    key: Optional[str] = Field(default=None, max_length=16)
    modifiers: List[Literal["command", "shift", "option", "control"]] = Field(default_factory=list)


class PowerActionArgs(BaseModel):
    action: Literal["lock_screen", "sleep", "sleep_display", "shutdown", "restart", "sign_out"]


class ScreenshotArgs(BaseModel):
    filename: Optional[str] = Field(default=None, max_length=120)
    directory: Optional[str] = Field(default=None, max_length=300)
    mode: Literal["primary", "display", "active_window", "full_desktop"] = "primary"
    display_index: int = Field(default=0, ge=0, le=16)


class SystemConnectivityArgs(BaseModel):
    feature: Literal["wifi", "bluetooth", "airdrop", "dark_mode"]
    action: Literal["on", "off", "status", "everyone", "contacts_only", "devices", "open_settings"] = "status"


class OpenSettingsArgs(BaseModel):
    page: Literal[
        "display",
        "sound",
        "wifi",
        "bluetooth",
        "battery",
        "power",
        "storage",
        "camera",
        "microphone",
        "accessibility",
        "apps",
        "windows_update",
    ]


# --- Handlers ---


async def _handle_manage_app(args: ManageAppArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import get_platform_adapter

    adapter = get_platform_adapter()
    if adapter.os_family == "windows":
        from jarvis.platform.windows_apps import get_windows_app_controller

        res = await get_windows_app_controller().manage_app(
            action=args.action,
            app_name=args.app_name,
            new_window=args.new_window,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if adapter.os_family == "linux":
        from jarvis.platform.linux_control import get_linux_app_controller

        res = await get_linux_app_controller().manage_app(
            action=args.action,
            app_name=args.app_name,
            new_window=args.new_window,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )

    if args.action == "list":
        res = await _run_applescript(
            'tell application "System Events" to get name of every application process whose background only is false'
        )
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        apps = [a.strip() for a in res.stdout.strip().split(",") if a.strip()]
        return ToolResult(
            success=True,
            output=f"Running applications ({len(apps)}): {', '.join(apps)}",
            data={"apps": apps},
        )

    if args.action == "list_installed":
        installed = await asyncio.to_thread(discover_installed_apps)
        names = sorted({app.name for app in installed}, key=str.lower)
        return ToolResult(
            success=True,
            verified=True,
            output=f"Installed macOS applications ({len(names)}): {', '.join(names[:80])}"
            + (" ..." if len(names) > 80 else ""),
            data={"apps": names, "count": len(names)},
        )

    if not args.app_name or not args.app_name.strip():
        return ToolResult(success=False, verified=False, output="app_name is required.", error="Missing app_name")

    raw_name = args.app_name.strip().replace('"', "")
    resolved_app = await asyncio.to_thread(resolve_macos_app, raw_name)
    app_name = resolved_app.name if resolved_app is not None else _clean_app_query(raw_name) or raw_name

    if args.action == "check_available":
        info = await asyncio.to_thread(check_application_availability, raw_name)
        if not info["installed"]:
            sug = f" Closest matches: {', '.join(info['suggestions'])}." if info["suggestions"] else ""
            return ToolResult(
                success=False,
                verified=True,
                output=f"Application '{raw_name}' is not installed on this Mac.{sug}",
                error=f"{raw_name} not installed",
                data=info,
            )
        status_txt = "installed and running" if info["running"] else "installed (not running)"
        return ToolResult(
            success=True,
            verified=True,
            output=f"{info['app_name']} is {status_txt}.",
            data=info,
        )

    if args.action == "open":
        already_running = await asyncio.to_thread(_is_app_running_native, resolved_app, app_name)
        if already_running is True and resolved_app is not None:
            # Bring existing instance forward cleanly without launching duplicates or waiting 1.6s
            if resolved_app.bundle_id:
                await _run_exec(["open", "-b", resolved_app.bundle_id])
            else:
                await _run_exec(["open", str(resolved_app.path)])
            return ToolResult(
                success=True,
                verified=True,
                output=f"{app_name} is already open and ready.",
                data={
                    "app_name": app_name,
                    "running": True,
                    "already_running": True,
                    "bundle_id": resolved_app.bundle_id,
                    "path": str(resolved_app.path),
                },
            )
        if resolved_app is not None:
            res = await _run_exec(["open", str(resolved_app.path)])
            if res.returncode != 0 and resolved_app.bundle_id:
                res = await _run_exec(["open", "-b", resolved_app.bundle_id])
            if res.returncode != 0:
                res = await _run_exec(["open", "-a", resolved_app.name])
        else:
            res = await _run_exec(["open", "-a", app_name])

        if res.returncode != 0:
            suggestions = await asyncio.to_thread(suggest_macos_apps, raw_name)
            hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
            err_msg = res.stderr.strip() or f"Application '{raw_name}' was not found on this Mac."
            return ToolResult(
                success=False,
                verified=False,
                output=f"Could not open {raw_name}: {err_msg}.{hint}".replace("..", "."),
                error=err_msg,
                data={"app_name": raw_name, "suggestions": suggestions},
            )

        running = False
        for wait_s in (0.25, 0.4, 0.5, 0.5):
            await asyncio.sleep(wait_s)
            native_running = await asyncio.to_thread(_is_app_running_native, resolved_app, app_name)
            if native_running is True:
                running = True
                break
            if native_running is None:
                chk = await _run_applescript(f'application "{app_name}" is running')
                if "true" in chk.stdout.lower():
                    running = True
                    break

        if not running:
            # Final fallback check via AppleScript in case bundle name differs from LS process name
            chk = await _run_applescript(f'application "{app_name}" is running')
            running = "true" in chk.stdout.lower()

        data_payload = {
            "app_name": app_name,
            "running": running,
            "bundle_id": resolved_app.bundle_id if resolved_app else "",
            "path": str(resolved_app.path) if resolved_app else "",
        }
        return ToolResult(
            success=True,
            verified=running,
            output=f"Opened {app_name}." if running else f"Launch requested for {app_name}, but process could not yet be verified as running.",
            data=data_payload,
        )

    if args.action == "switch":
        res = await _run_applescript(f'tell application "{app_name}" to activate')
        if res.returncode != 0 and resolved_app is not None:
            res = await _run_exec(["open", str(resolved_app.path)])
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output=f"Switched to {app_name}.", data={"app_name": app_name})

    if args.action == "minimize":
        script = (
            f'tell application "System Events" to tell process "{app_name}" '
            'to set value of attribute "AXMinimized" of windows to true'
        )
        res = await _run_applescript(script)
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output=f"Minimized {app_name} windows.")

    if args.action in ("maximize", "restore"):
        act_script = (
            f'tell application "System Events" to tell process "{app_name}" '
            + (
                'to set value of attribute "AXMinimized" of windows to false'
                if args.action == "restore"
                else 'to set value of attribute "AXFullScreen" of front window to true'
            )
        )
        res = await _run_applescript(act_script)
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        verb = "Restored" if args.action == "restore" else "Maximized"
        return ToolResult(success=True, output=f"{verb} {app_name} windows.")

    if args.action == "close":
        res = await _run_applescript(f'tell application "{app_name}" to quit')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output=f"Closed {app_name}.")

    return ToolResult(success=False, verified=False, output="Unsupported action.")


async def _handle_open_item(args: OpenItemArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import get_platform_adapter

    target = args.target.strip()
    m_pref = re.match(r"^(?:Created\s+file|Saved\s+(?:file|document|report)\s+(?:to|at))\s+(.+?)\.?$", target, re.IGNORECASE)
    if m_pref:
        target = m_pref.group(1).strip()

    req_app_name = args.app_name.strip() if args.app_name else None
    adapter = get_platform_adapter()
    if adapter.os_family == "windows":
        from jarvis.platform.windows_apps import get_windows_app_controller

        res = await get_windows_app_controller().open_item(
            target=target,
            app_name=req_app_name,
            reveal_in_folder=args.reveal_in_folder,
            authorized_roots=ctx.authorized_roots,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if adapter.os_family == "linux":
        from jarvis.platform.linux_control import get_linux_app_controller

        res = await get_linux_app_controller().open_item(
            target=target,
            app_name=req_app_name,
            reveal_in_folder=args.reveal_in_folder,
            authorized_roots=ctx.authorized_roots,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    resolved_app: Optional[InstalledApp] = None
    if req_app_name:
        resolved_app = await asyncio.to_thread(resolve_macos_app, req_app_name)
        if resolved_app is None:
            sug = await asyncio.to_thread(suggest_macos_apps, req_app_name)
            hint = f" Closest installed alternatives: {', '.join(sug)}." if sug else ""
            return ToolResult(
                success=False,
                verified=False,
                output=f"Application '{req_app_name}' is unavailable on this Mac.{hint}",
                error=f"{req_app_name} unavailable",
                data={"app_name": req_app_name, "suggestions": sug},
            )

    if "." in target and " " not in target and not target.startswith(("/", "~", "http://", "https://", "file://")):
        # Allow domain shorthands like "youtube.com" or "www.youtube.com"
        candidate_path = Path(os.path.expanduser(target))
        if not candidate_path.exists():
            target = f"https://{target}"

    parsed = urllib.parse.urlsplit(target)
    if parsed.scheme and parsed.scheme.lower() not in ("", "http", "https"):
        raise BlockedActionError(f"Blocked unsupported URL scheme '{parsed.scheme}:' in open_item.")
    if parsed.username or parsed.password:
        raise BlockedActionError("URLs containing embedded credentials are blocked in open_item.")

    if target.startswith(("http://", "https://")):
        cmd = (
            (["open", "-b", resolved_app.bundle_id, target] if resolved_app.bundle_id else ["open", "-a", resolved_app.name, target])
            if resolved_app is not None
            else ["open", target]
        )
        res = await _run_exec(cmd)
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        via = f" in {resolved_app.name}" if resolved_app is not None else ""
        return ToolResult(
            success=True,
            verified=True,
            output=f"Opened URL{via}: {target}",
            data={"url": target, "app_name": resolved_app.name if resolved_app else None},
        )

    resolved = validate_path(target, authorized_roots=ctx.authorized_roots, must_exist=True)
    if args.reveal_in_folder:
        cmd = ["open", "-R", str(resolved)]
    else:
        cmd = (
            (["open", "-b", resolved_app.bundle_id, str(resolved)] if resolved_app.bundle_id else ["open", "-a", resolved_app.name, str(resolved)])
            if resolved_app is not None
            else ["open", str(resolved)]
        )
    res = await _run_exec(cmd)
    if res.returncode != 0:
        return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
    via = f" in {resolved_app.name}" if resolved_app is not None else ""
    return ToolResult(
        success=True,
        verified=True,
        output=f"Opened {resolved}{via}.",
        data={"path": str(resolved), "app_name": resolved_app.name if resolved_app else None},
    )


def _get_display_brightness() -> Optional[int]:
    """Read main display brightness (0-100) using macOS DisplayServices/CoreDisplay."""
    if platform.system() != "Darwin":
        return None
    try:
        import ctypes
        import Quartz

        did = Quartz.CGMainDisplayID()
        try:
            ds = ctypes.CDLL("/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices")
            ds.DisplayServicesGetBrightness.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_float)]
            ds.DisplayServicesGetBrightness.restype = ctypes.c_int32
            val = ctypes.c_float()
            if ds.DisplayServicesGetBrightness(did, ctypes.byref(val)) == 0:
                return max(0, min(100, int(round(float(val.value) * 100.0))))
        except Exception:
            pass

        cd = ctypes.CDLL("/System/Library/Frameworks/CoreDisplay.framework/CoreDisplay")
        cd.CoreDisplay_Display_GetUserBrightness.argtypes = [ctypes.c_uint32]
        cd.CoreDisplay_Display_GetUserBrightness.restype = ctypes.c_double
        val_d = float(cd.CoreDisplay_Display_GetUserBrightness(did))
        return max(0, min(100, int(round(val_d * 100.0))))
    except Exception:
        return None


def _set_display_brightness(percent: int) -> Optional[int]:
    """Set main display brightness (0-100) and return verified level, or None if unavailable."""
    if platform.system() != "Darwin":
        return None
    clamped = max(0, min(100, int(percent)))
    target_f = clamped / 100.0
    try:
        import ctypes
        import Quartz

        did = Quartz.CGMainDisplayID()
        try:
            ds = ctypes.CDLL("/System/Library/PrivateFrameworks/DisplayServices.framework/DisplayServices")
            ds.DisplayServicesSetBrightness.argtypes = [ctypes.c_uint32, ctypes.c_float]
            ds.DisplayServicesSetBrightness.restype = ctypes.c_int32
            if ds.DisplayServicesSetBrightness(did, ctypes.c_float(target_f)) == 0:
                readback = _get_display_brightness()
                return readback if readback is not None else clamped
        except Exception:
            pass

        cd = ctypes.CDLL("/System/Library/Frameworks/CoreDisplay.framework/CoreDisplay")
        cd.CoreDisplay_Display_SetUserBrightness.argtypes = [ctypes.c_uint32, ctypes.c_double]
        cd.CoreDisplay_Display_SetUserBrightness.restype = ctypes.c_int32
        cd.CoreDisplay_Display_SetUserBrightness(did, ctypes.c_double(target_f))
        readback = _get_display_brightness()
        return readback if readback is not None else clamped
    except Exception:
        return None


async def _get_volume_state() -> Tuple[Optional[int], bool, Optional[str]]:
    res = await _run_applescript('output volume of (get volume settings) & "," & output muted of (get volume settings)')
    if res.returncode != 0:
        return None, False, res.stderr.strip() or "Failed to read volume."
    parts = res.stdout.strip().split(",")
    try:
        vol = int(parts[0].strip())
    except (ValueError, IndexError):
        vol = None
    muted = len(parts) > 1 and parts[1].strip().lower() == "true"
    return vol, muted, None


async def _handle_audio_display(args: SystemAudioDisplayArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import get_platform_adapter

    if get_platform_adapter().os_family == "windows":
        from jarvis.platform.windows_system import get_windows_system_controller

        res = await get_windows_system_controller().handle_audio_display(
            action=args.action,
            level=args.level,
            monitor_target=args.monitor_target,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if get_platform_adapter().os_family == "linux":
        from jarvis.platform.linux_control import get_linux_system_controller

        res = await get_linux_system_controller().handle_audio_display(
            action=args.action,
            level=args.level,
            monitor_target=args.monitor_target,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )

    if args.action == "get_volume":
        vol, muted, err = await _get_volume_state()
        if err is not None:
            return ToolResult(success=False, verified=False, output=err, error=err)
        return ToolResult(
            success=True,
            verified=True,
            output=f"System volume is {vol}% (muted: {muted}).",
            data={"volume": vol, "muted": muted},
        )

    if args.action in ("set_volume", "volume_up", "volume_down"):
        if args.action == "set_volume":
            if args.level is None:
                return ToolResult(success=False, verified=False, output="Volume level (0-100) is required.")
            target = max(0, min(100, int(args.level)))
        else:
            cur_vol, _, err = await _get_volume_state()
            if err is not None or cur_vol is None:
                return ToolResult(success=False, verified=False, output=err or "Could not read current volume.", error=err)
            step = args.level if args.level is not None else 15
            delta = step if args.action == "volume_up" else -step
            target = max(0, min(100, cur_vol + delta))

        script = (
            f"set volume output volume {target} without output muted"
            if target > 0
            else "set volume output volume 0"
        )
        res = await _run_applescript(script)
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        actual_vol, muted, _ = await _get_volume_state()
        final_vol = actual_vol if actual_vol is not None else target
        return ToolResult(
            success=True,
            verified=(actual_vol is not None),
            output=f"System volume set to {final_vol}%.",
            data={"volume": final_vol, "muted": muted},
        )

    if args.action == "mute":
        res = await _run_applescript("set volume with output muted")
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        vol, muted, _ = await _get_volume_state()
        return ToolResult(
            success=True,
            verified=bool(muted),
            output="System audio muted.",
            data={"volume": vol, "muted": muted},
        )

    if args.action == "unmute":
        res = await _run_applescript("set volume without output muted")
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        vol, muted, _ = await _get_volume_state()
        return ToolResult(
            success=True,
            verified=(not muted),
            output="System audio unmuted.",
            data={"volume": vol, "muted": muted},
        )

    if args.action == "get_brightness":
        cur = await asyncio.to_thread(_get_display_brightness)
        if cur is None:
            return ToolResult(
                success=False,
                verified=False,
                output="Unable to read display brightness on this display.",
                error="Brightness read unsupported",
            )
        return ToolResult(
            success=True,
            verified=True,
            output=f"Display brightness is {cur}%.",
            data={"brightness": cur},
        )

    if args.action == "set_brightness":
        if args.level is None:
            return ToolResult(success=False, verified=False, output="Brightness level (0-100) is required.")
        applied = await asyncio.to_thread(_set_display_brightness, args.level)
        if applied is None:
            return ToolResult(
                success=False,
                verified=False,
                output="Unable to set display brightness on this display (no supported DisplayServices hardware handle).",
                error="DisplayServices unavailable",
            )
        return ToolResult(
            success=True,
            verified=True,
            output=f"Display brightness set to {applied}%.",
            data={"brightness": applied},
        )

    if args.action in ("brightness_up", "brightness_down"):
        cur = await asyncio.to_thread(_get_display_brightness)
        if cur is not None:
            step = args.level if args.level is not None else 15
            target = max(0, min(100, cur + (step if args.action == "brightness_up" else -step)))
            applied = await asyncio.to_thread(_set_display_brightness, target)
            if applied is not None:
                return ToolResult(
                    success=True,
                    verified=True,
                    output=f"Display brightness set to {applied}%.",
                    data={"brightness": applied},
                )
        keycode = 144 if args.action == "brightness_up" else 145
        res = await _run_applescript(f'tell application "System Events" to key code {keycode}')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, verified=True, output=f"Adjusted display brightness ({args.action}).")

    return ToolResult(success=False, verified=False, output="Unsupported audio/display action.")


async def _handle_system_info(args: SystemInfoArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import format_hardware_answer, get_hardware_service, get_platform_adapter

    focus = (args.focus or "all").strip().lower()
    if focus in ("processor", "memory", "ram", "gpu", "acceleration", "ollama", "hardware"):
        hw = await get_hardware_service().get_profile()
        return ToolResult(
            success=True,
            verified=True,
            output=format_hardware_answer(hw, focus=focus),
            data=hw.to_dict(),
        )

    if get_platform_adapter().os_family == "windows":
        from jarvis.platform.windows_system import get_windows_system_controller

        res = await get_windows_system_controller().handle_system_info(focus=args.focus)
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if get_platform_adapter().os_family == "linux":
        from jarvis.platform.linux_control import get_linux_system_controller

        res = await get_linux_system_controller().handle_system_info(focus=args.focus)
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )

    cpu = await asyncio.to_thread(psutil.cpu_percent, 0.2)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    batt = psutil.sensors_battery()

    batt_str = "Unavailable"
    batt_data = {}
    if batt is not None:
        state = "charging" if batt.power_plugged else "on battery"
        batt_str = f"{batt.percent:.0f}% ({state})"
        batt_data = {"percent": round(batt.percent, 1), "plugged_in": bool(batt.power_plugged)}
    else:
        pm = await _run_exec(["pmset", "-g", "batt"])
        if pm.returncode == 0 and "%" in pm.stdout:
            batt_str = pm.stdout.strip().splitlines()[-1].strip()

    ram_used_gb = mem.used / (1024 ** 3)
    ram_total_gb = mem.total / (1024 ** 3)
    disk_free_gb = disk.free / (1024 ** 3)
    disk_total_gb = disk.total / (1024 ** 3)

    summary = (
        f"CPU: {cpu:.1f}% | Memory: {ram_used_gb:.1f}/{ram_total_gb:.1f} GB ({mem.percent:.0f}%) | "
        f"Storage: {disk_free_gb:.1f} GB free of {disk_total_gb:.1f} GB | Battery: {batt_str}"
    )
    return ToolResult(
        success=True,
        output=summary,
        data={
            "cpu_percent": cpu,
            "memory_percent": mem.percent,
            "memory_used_gb": round(ram_used_gb, 2),
            "memory_total_gb": round(ram_total_gb, 2),
            "disk_free_gb": round(disk_free_gb, 2),
            "disk_total_gb": round(disk_total_gb, 2),
            "battery": batt_data or batt_str,
        },
    )


def _music_library_path() -> Path:
    from jarvis.platform.paths import resolve_app_paths

    paths = resolve_app_paths()
    user_path = paths.config_dir / "music_library.json"
    if user_path.is_file():
        return user_path
    bundled_path = paths.resources_dir / "config_defaults" / "music_library.json"
    if bundled_path.is_file():
        return bundled_path
    return Path("config/music_library.json")


def _lookup_music_library(query: str) -> Optional[Dict[str, str]]:
    """Find a matching saved track or playlist in config/music_library.json."""
    lib_path = _music_library_path()
    if not lib_path.is_file():
        return None
    try:
        data = json.loads(lib_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    q = " ".join(query.lower().split())
    for item in data.get("tracks", []):
        title = str(item.get("title", ""))
        artist = str(item.get("artist", ""))
        combined = f"{title} {artist}".lower()
        if q in title.lower() or q in combined:
            return item
    for pl in data.get("playlists", []):
        name = str(pl.get("name", ""))
        if q in name.lower():
            return pl
    return None


def _save_music_library_uri(query: str, uri: str) -> None:
    """Cache resolved spotify_uri on matching track in config/music_library.json."""
    lib_path = _music_library_path()
    if not lib_path.is_file():
        return
    try:
        data = json.loads(lib_path.read_text(encoding="utf-8"))
        q = " ".join(query.lower().split())
        updated = False
        for item in data.get("tracks", []):
            title = str(item.get("title", ""))
            artist = str(item.get("artist", ""))
            combined = f"{title} {artist}".lower()
            if q in title.lower() or q in combined or title.lower() in q:
                item["spotify_uri"] = uri
                updated = True
                break
        if updated:
            lib_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except Exception:
        pass


async def _resolve_spotify_track_uri(query: str) -> Optional[str]:
    """Resolve a song query to a `spotify:track:<id>` URI using headless Playwright."""
    import re

    try:
        from playwright.async_api import async_playwright

        encoded = urllib.parse.quote(query)
        url = f"https://open.spotify.com/search/{encoded}"
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            try:
                page = await browser.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=15000)
                await page.wait_for_selector('a[href*="/track/"]', timeout=12000)
                href = await page.get_attribute('a[href*="/track/"]', "href")
                if href:
                    m = re.search(r"/track/([A-Za-z0-9]{22})", href)
                    if m:
                        return f"spotify:track:{m.group(1)}"
            finally:
                await browser.close()
    except Exception:
        return None
    return None


async def _handle_media_control(args: MediaControlArgs, ctx: ToolContext) -> ToolResult:
    if args.action == "list_songs":
        lib_path = _music_library_path()
        if not lib_path.is_file():
            return ToolResult(success=True, output="No saved songs in music_library.json.", data={"tracks": []})
        data = json.loads(lib_path.read_text(encoding="utf-8"))
        tracks = data.get("tracks", [])
        preview = ", ".join(f"{t['title']} ({t['artist']})" for t in tracks[:15])
        return ToolResult(
            success=True,
            output=f"Saved library has {len(tracks)} track(s). Sample: {preview}",
            data={"count": len(tracks), "tracks": tracks},
        )

    if args.action == "play_song":
        if not args.query or not args.query.strip():
            return ToolResult(success=False, verified=False, output="Song or playlist query is required.")
        clean_query = " ".join(args.query.replace("+", " ").split())
        matched = _lookup_music_library(clean_query)
        search_term = f"{matched['title']} {matched.get('artist', '')}".strip() if matched else clean_query
        uri = matched.get("spotify_uri") if matched else None

        # Ensure Spotify is running
        chk = await _run_applescript('application "Spotify" is running')
        if "true" not in chk.stdout.lower():
            await _run_exec(["open", "-a", "Spotify"])
            for _ in range(10):
                await asyncio.sleep(0.4)
                chk = await _run_applescript('application "Spotify" is running')
                if "true" in chk.stdout.lower():
                    break
            await asyncio.sleep(1.2)

        if not uri:
            uri = await _resolve_spotify_track_uri(search_term)
            if uri and matched:
                _save_music_library_uri(clean_query, uri)

        if uri:
            res = await _run_applescript(
                f'tell application "Spotify"\n'
                f'    play track "{uri}"\n'
                f'    delay 0.4\n'
                f'    return (name of current track) & " - " & (player state as string)\n'
                f'end tell'
            )
            if res.returncode == 0:
                return ToolResult(
                    success=True,
                    verified=True,
                    output=f"Now playing on Spotify: {res.stdout.strip()}",
                    data={"query": search_term, "uri": uri, "status": res.stdout.strip()},
                )

        encoded = urllib.parse.quote(search_term)
        await _run_exec(["open", f"spotify:search:{encoded}"])
        return ToolResult(
            success=True,
            verified=False,
            output=f"Opened Spotify search for '{search_term}'. Could not auto-resolve track URI.",
            data={"query": search_term, "matched_library": bool(matched)},
        )

    target_app = args.app_name.strip() if args.app_name else None

    # Auto-detect running Spotify or Music if no app_name was specified
    if target_app is None:
        for candidate in ("Spotify", "Music"):
            chk = await _run_applescript(f'application "{candidate}" is running')
            if "true" in chk.stdout.lower():
                target_app = candidate
                break

    if target_app and target_app.lower() in ("spotify", "music"):
        app = "Spotify" if target_app.lower() == "spotify" else "Music"
        chk = await _run_applescript(f'application "{app}" is running')
        if "true" not in chk.stdout.lower():
            await _run_exec(["open", "-a", app])
            for _ in range(10):
                await asyncio.sleep(0.4)
                chk = await _run_applescript(f'application "{app}" is running')
                if "true" in chk.stdout.lower():
                    break
            await asyncio.sleep(1.0)

        as_cmd = {
            "play": "play",
            "pause": "pause",
            "play_pause": "playpause",
            "next": "next track",
            "previous": "previous track",
        }[args.action]
        res = await _run_applescript(f'tell application "{app}" to {as_cmd}')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)

        state_res = await _run_applescript(f'tell application "{app}" to player state as string')
        pstate = state_res.stdout.strip() if state_res.returncode == 0 else "unknown"
        return ToolResult(
            success=True,
            verified=True,
            output=f"{app} {args.action} executed (player state: {pstate}).",
            data={"app": app, "action": args.action, "player_state": pstate},
        )

    def _send_media_key() -> None:
        import Quartz

        key_map = {"play": 16, "pause": 16, "play_pause": 16, "next": 17, "previous": 18}
        nx_key = key_map[args.action]
        for down in (True, False):
            flags = 0xA00 if down else 0xB00
            ev = Quartz.NSEvent.otherEventWithType_location_modifierFlags_timestamp_windowNumber_context_subtype_data1_data2_(
                14,
                (0, 0),
                flags,
                0,
                0,
                None,
                8,
                (nx_key << 16) | (0xA << 8 if down else 0xB << 8),
                -1,
            )
            Quartz.CGEventPost(0, ev.CGEvent())

    try:
        await asyncio.to_thread(_send_media_key)
        return ToolResult(success=True, output=f"Sent media command: {args.action}.")
    except Exception as exc:
        return ToolResult(success=False, verified=False, output=f"Media control failed: {exc}", error=str(exc))


async def _handle_window_shortcut(args: WindowShortcutArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import get_platform_adapter

    adapter = get_platform_adapter()
    if adapter.os_family == "linux":
        from jarvis.platform.linux_control import get_linux_app_controller

        ctrl = get_linux_app_controller()
        if args.action == "minimize_front":
            return ToolResult(
                success=False,
                verified=False,
                output="Front-window minimization is restricted on Wayland or requires xdotool on X11.",
                error="Unsupported on current Linux session",
            )
        if args.action in ("zoom_front", "hide_front", "shortcut"):
            listing = await asyncio.to_thread(ctrl.list_running_windows)
            return ToolResult(
                success=False,
                verified=False,
                output=f"Arbitrary synthetic window action '{args.action}' is restricted on Linux ({listing['session_type']}).",
                error="Unsupported on Linux",
                data=listing,
            )
    if adapter.os_family == "windows":
        return ToolResult(
            success=False,
            verified=False,
            output="Use manage_application or direct window controls on Windows.",
            error="Use manage_application",
        )

    if args.action == "minimize_front":
        script = 'tell application "System Events" to set value of attribute "AXMinimized" of window 1 of (first application process whose frontmost is true) to true'
    elif args.action == "zoom_front":
        script = 'tell application "System Events" to click button 2 of window 1 of (first application process whose frontmost is true)'
    elif args.action == "hide_front":
        script = 'tell application "System Events" to set visible of (first application process whose frontmost is true) to false'
    elif args.action == "shortcut":
        if not args.key:
            return ToolResult(success=False, verified=False, output="key is required for shortcut.")
        clean_key = args.key.strip().replace('"', "")
        mods = ", ".join(f"{m} down" for m in args.modifiers)
        using_clause = f" using {{{mods}}}" if mods else ""
        script = f'tell application "System Events" to keystroke "{clean_key}"{using_clause}'
    else:
        return ToolResult(success=False, verified=False, output="Unsupported window action.")

    res = await _run_applescript(script)
    if res.returncode != 0:
        return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
    return ToolResult(success=True, output=f"Executed {args.action}.")


async def _handle_power_action(args: PowerActionArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import get_platform_adapter

    if get_platform_adapter().os_family == "windows":
        from jarvis.platform.windows_system import get_windows_system_controller

        res = await get_windows_system_controller().handle_power_action(args.action)
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if get_platform_adapter().os_family == "linux":
        from jarvis.platform.linux_control import get_linux_system_controller

        res = await get_linux_system_controller().handle_power_action(args.action)
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )

    if args.action in ("sleep_display", "sleep"):
        res = await _run_exec(["pmset", "displaysleepnow"])
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        return ToolResult(success=True, output="Display put to sleep.")

    if args.action == "lock_screen":
        res = await _run_applescript('tell application "System Events" to keystroke "q" using {control down, command down}')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output="Screen locked.")

    if args.action == "sign_out":
        res = await _run_applescript('tell application "loginwindow" to «event aevtrlgo»')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output="Sign-out requested.")

    if args.action == "shutdown":
        res = await _run_applescript('tell application "System Events" to shut down')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output="System shutdown initiated.")

    if args.action == "restart":
        res = await _run_applescript('tell application "System Events" to restart')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output="System restart initiated.")

    return ToolResult(success=False, verified=False, output="Unsupported power action.")


async def _handle_screenshot(args: ScreenshotArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import get_platform_adapter

    if get_platform_adapter().os_family == "windows":
        from jarvis.platform.windows_system import get_windows_system_controller

        res = await get_windows_system_controller().handle_screenshot(
            filename=args.filename,
            directory=args.directory,
            mode=args.mode,
            display_index=args.display_index,
            authorized_roots=ctx.authorized_roots,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if get_platform_adapter().os_family == "linux":
        from jarvis.platform.linux_control import get_linux_system_controller

        res = await get_linux_system_controller().handle_screenshot(
            filename=args.filename,
            directory=args.directory,
            mode=args.mode,
            display_index=args.display_index,
            authorized_roots=ctx.authorized_roots,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )

    if not shutil.which("screencapture"):
        return ToolResult(success=False, verified=False, output="screencapture utility not found.")

    target_dir = validate_path(
        args.directory or str(Path.home() / "Desktop"),
        authorized_roots=ctx.authorized_roots,
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    name = args.filename or f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    if not name.lower().endswith(".png"):
        name += ".png"
    dest = validate_path(str(target_dir / os.path.basename(name)), authorized_roots=ctx.authorized_roots)

    res = await _run_exec(["screencapture", "-x", str(dest)])
    if res.returncode != 0 or not dest.is_file():
        raw_err = res.stderr.strip()
        if "could not create image" in raw_err.lower() or not raw_err:
            err = (
                "Screen Recording permission is required for your terminal/IDE app "
                "(e.g., Visual Studio Code or Terminal) in System Settings > Privacy & Security > Screen Recording. "
                "Restart the app after enabling it."
            )
        else:
            err = raw_err
        return ToolResult(success=False, verified=False, output=f"Screenshot failed: {err}", error=err)
    return ToolResult(
        success=True,
        verified=True,
        output=f"Screenshot saved to {dest}.",
        data={"path": str(dest), "size_bytes": dest.stat().st_size},
    )


def _run_bluetooth_subprocess(op: Literal["get", "on", "off"]) -> Tuple[Optional[bool], Optional[str]]:
    """Run IOBluetooth controller calls in an isolated child process so macOS TCC can never abort the server."""
    if platform.system() != "Darwin":
        return None, "Unsupported OS"

    code = (
        "import ctypes, sys, time\n"
        "iob = ctypes.CDLL('/System/Library/Frameworks/IOBluetooth.framework/IOBluetooth')\n"
        "iob.IOBluetoothPreferenceGetControllerPowerState.restype = ctypes.c_int\n"
        "iob.IOBluetoothPreferenceSetControllerPowerState.argtypes = [ctypes.c_int]\n"
        "iob.IOBluetoothPreferenceSetControllerPowerState.restype = ctypes.c_void_p\n"
        "op = sys.argv[1]\n"
        "if op in ('on', 'off'):\n"
        "    iob.IOBluetoothPreferenceSetControllerPowerState(1 if op == 'on' else 0)\n"
        "    time.sleep(0.55)\n"
        "print(int(iob.IOBluetoothPreferenceGetControllerPowerState()))\n"
    )
    try:
        res = subprocess.run(
            [sys.executable, "-c", code, op],
            capture_output=True,
            text=True,
            timeout=6.0,
            check=False,
        )
        if res.returncode == 0:
            out = res.stdout.strip().splitlines()[-1].strip() if res.stdout.strip() else ""
            if out in ("0", "1"):
                return (out == "1"), None
        if res.returncode < 0:
            return (
                None,
                "macOS Privacy/TCC blocked Bluetooth access (Grant Bluetooth permission in System Settings > Privacy & Security > Bluetooth).",
            )
        return None, (res.stderr.strip() or f"Bluetooth helper exited with code {res.returncode}")
    except Exception as exc:
        return None, str(exc)


def _get_bluetooth_power_native() -> Optional[bool]:
    state, _ = _run_bluetooth_subprocess("get")
    if state is not None:
        return state
    if platform.system() == "Darwin":
        try:
            sp = subprocess.run(
                ["system_profiler", "SPBluetoothDataType"],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            for line in sp.stdout.splitlines():
                stripped = line.strip().lower()
                if stripped.startswith("state:"):
                    return "on" in stripped
        except Exception:
            pass
    return None


def _set_bluetooth_power_native(turn_on: bool) -> Optional[bool]:
    state, _ = _run_bluetooth_subprocess("on" if turn_on else "off")
    return state


def _find_wifi_device() -> Optional[str]:
    if platform.system() != "Darwin":
        return None
    res = subprocess.run(["networksetup", "-listallhardwareports"], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None
    lines = res.stdout.splitlines()
    for idx, line in enumerate(lines):
        if "Wi-Fi" in line or "AirPort" in line:
            for nxt in lines[idx : idx + 4]:
                if nxt.strip().startswith("Device:"):
                    return nxt.split(":", 1)[1].strip()
    return None


def _get_wifi_power(dev: str) -> Optional[bool]:
    res = subprocess.run(["networksetup", "-getairportpower", dev], capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None
    low = res.stdout.lower()
    if ": on" in low:
        return True
    if ": off" in low:
        return False
    return None


def _get_airdrop_mode() -> Optional[str]:
    if platform.system() != "Darwin":
        return None
    res = subprocess.run(
        ["defaults", "read", "com.apple.sharingd", "DiscoverableMode"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return "Off"
    val = res.stdout.strip()
    return val or "Off"


async def _handle_system_connectivity(args: SystemConnectivityArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import get_platform_adapter

    if get_platform_adapter().os_family == "windows":
        from jarvis.platform.windows_system import get_windows_system_controller

        res = await get_windows_system_controller().handle_connectivity(
            feature=args.feature,
            action=args.action,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if get_platform_adapter().os_family == "linux":
        from jarvis.platform.linux_control import get_linux_system_controller

        res = await get_linux_system_controller().handle_connectivity(
            feature=args.feature,
            action=args.action,
        )
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )

    if platform.system() != "Darwin":
        return ToolResult(
            success=False,
            verified=False,
            output="System connectivity controls currently require macOS.",
            error="Unsupported OS",
        )

    if args.feature == "bluetooth":
        if args.action == "status":
            state = await asyncio.to_thread(_get_bluetooth_power_native)
            if state is None:
                return ToolResult(success=False, verified=False, output="Unable to query Bluetooth status.", error="IOBluetooth error")
            label = "on" if state else "off"
            return ToolResult(success=True, verified=True, output=f"Bluetooth is {label}.", data={"bluetooth": state})
        if args.action not in ("on", "off"):
            return ToolResult(success=False, verified=False, output="Bluetooth action must be 'on', 'off', or 'status'.")
        want_on = args.action == "on"
        actual = await asyncio.to_thread(_set_bluetooth_power_native, want_on)
        if actual is None and shutil.which("blueutil"):
            await _run_exec(["blueutil", "--power", "1" if want_on else "0"])
            await asyncio.sleep(0.4)
            actual = await asyncio.to_thread(_get_bluetooth_power_native)
        if actual is None:
            return ToolResult(success=False, verified=False, output="Unable to change Bluetooth power state on this Mac.", error="BT control unavailable")
        label = "on" if actual else "off"
        return ToolResult(
            success=(actual == want_on),
            verified=(actual == want_on),
            output=f"Bluetooth turned {label}." if actual == want_on else f"Bluetooth remained {label}.",
            data={"bluetooth": actual},
        )

    if args.feature == "wifi":
        dev = await asyncio.to_thread(_find_wifi_device)
        if not dev:
            return ToolResult(success=False, verified=False, output="No Wi-Fi hardware interface found.", error="Missing Wi-Fi device")
        if args.action == "status":
            state = await asyncio.to_thread(_get_wifi_power, dev)
            if state is None:
                return ToolResult(success=False, verified=False, output="Unable to read Wi-Fi power status.", error="Wi-Fi query failed")
            label = "on" if state else "off"
            return ToolResult(success=True, verified=True, output=f"Wi-Fi is {label} ({dev}).", data={"wifi": state, "device": dev})
        if args.action not in ("on", "off"):
            return ToolResult(success=False, verified=False, output="Wi-Fi action must be 'on', 'off', or 'status'.")
        want_on = args.action == "on"
        res = await _run_exec(["networksetup", "-setairportpower", dev, "on" if want_on else "off"])
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=f"Could not change Wi-Fi: {res.stderr.strip()}", error=res.stderr)
        await asyncio.sleep(0.5)
        actual = await asyncio.to_thread(_get_wifi_power, dev)
        label = "on" if actual else "off"
        ok = actual == want_on if actual is not None else True
        return ToolResult(
            success=ok,
            verified=(actual == want_on),
            output=f"Wi-Fi turned {'on' if want_on else 'off'} ({dev}).",
            data={"wifi": actual, "device": dev},
        )

    if args.feature == "airdrop":
        if args.action == "status":
            mode = await asyncio.to_thread(_get_airdrop_mode)
            return ToolResult(success=True, verified=True, output=f"AirDrop is set to {mode}.", data={"airdrop": mode})
        target_mode = {
            "on": "Everyone",
            "everyone": "Everyone",
            "contacts_only": "Contacts Only",
            "off": "Off",
        }.get(args.action)
        if not target_mode:
            return ToolResult(success=False, verified=False, output="Unsupported AirDrop mode.")

        # AirDrop requires both Wi-Fi and Bluetooth when enabled
        if target_mode != "Off":
            bt_state = await asyncio.to_thread(_get_bluetooth_power_native)
            if bt_state is False:
                await asyncio.to_thread(_set_bluetooth_power_native, True)
            dev = await asyncio.to_thread(_find_wifi_device)
            if dev and (await asyncio.to_thread(_get_wifi_power, dev)) is False:
                await _run_exec(["networksetup", "-setairportpower", dev, "on"])

        w_res = await _run_exec(["defaults", "write", "com.apple.sharingd", "DiscoverableMode", "-string", target_mode])
        if w_res.returncode != 0:
            return ToolResult(success=False, verified=False, output=f"Failed to set AirDrop: {w_res.stderr.strip()}", error=w_res.stderr)
        await _run_exec(["killall", "sharingd"])
        await asyncio.sleep(0.35)
        actual_mode = await asyncio.to_thread(_get_airdrop_mode)
        matched = (actual_mode or "").lower() == target_mode.lower()
        return ToolResult(
            success=matched,
            verified=matched,
            output=f"AirDrop set to {actual_mode or target_mode}." + (" (Wi-Fi & Bluetooth enabled.)" if target_mode != "Off" else ""),
            data={"airdrop": actual_mode or target_mode},
        )

    if args.feature == "dark_mode":
        if args.action == "status":
            res = await _run_applescript('tell application "System Events" to tell appearance preferences to get dark mode')
            if res.returncode != 0:
                return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
            is_dark = "true" in res.stdout.lower()
            return ToolResult(success=True, verified=True, output=f"Dark Mode is {'on' if is_dark else 'off'}.", data={"dark_mode": is_dark})
        if args.action not in ("on", "off"):
            return ToolResult(success=False, verified=False, output="Dark Mode action must be 'on', 'off', or 'status'.")
        want_dark = args.action == "on"
        res = await _run_applescript(
            f'tell application "System Events" to tell appearance preferences to set dark mode to {"true" if want_dark else "false"}'
        )
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        chk = await _run_applescript('tell application "System Events" to tell appearance preferences to get dark mode')
        actual_dark = "true" in chk.stdout.lower() if chk.returncode == 0 else want_dark
        return ToolResult(
            success=True,
            verified=(chk.returncode == 0 and actual_dark == want_dark),
            output=f"Dark Mode turned {'on' if actual_dark else 'off'}.",
            data={"dark_mode": actual_dark},
        )

    return ToolResult(success=False, verified=False, output="Unsupported connectivity feature.")


async def _handle_open_system_settings(args: OpenSettingsArgs, ctx: ToolContext) -> ToolResult:
    from jarvis.platform import get_platform_adapter

    adapter = get_platform_adapter()
    if adapter.os_family == "windows":
        from jarvis.platform.windows_system import get_windows_system_controller

        res = await get_windows_system_controller().handle_open_settings(args.page)
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if adapter.os_family == "linux":
        from jarvis.platform.linux_control import get_linux_system_controller

        res = await get_linux_system_controller().handle_open_settings(args.page)
        return ToolResult(
            success=bool(res.get("success", False)),
            verified=bool(res.get("verified", False)),
            output=str(res.get("output") or ""),
            data=dict(res.get("data") or {}),
            error=res.get("error"),
        )
    if adapter.os_family == "macos":
        pane_map = {
            "display": "com.apple.Displays-Settings.extension",
            "sound": "com.apple.Sound-Settings.extension",
            "wifi": "com.apple.wifi-settings-extension",
            "bluetooth": "com.apple.BluetoothSettings",
            "battery": "com.apple.Battery-Settings.extension",
            "power": "com.apple.Battery-Settings.extension",
            "storage": "com.apple.settings.Storage",
            "camera": "com.apple.preference.security?Privacy_Camera",
            "microphone": "com.apple.preference.security?Privacy_Microphone",
            "accessibility": "com.apple.preference.security?Privacy_Accessibility",
            "apps": "com.apple.SystemPreferences",
            "windows_update": "com.apple.Software-Update-Settings.extension",
        }
        ext = pane_map.get(args.page, "")
        url = f"x-apple.systempreferences:{ext}" if ext else "x-apple.systempreferences:"
        proc = await _run_exec(["open", url])
        ok = proc.returncode == 0
        return ToolResult(
            success=ok,
            verified=ok,
            output=f"Opened macOS {args.page.replace('_', ' ')} settings." if ok else (proc.stderr.strip() or "Could not open System Settings."),
            data={"page": args.page},
            error=None if ok else proc.stderr.strip(),
        )
    return ToolResult(success=False, verified=False, output=f"Opening system settings is not supported on {adapter.os_name} yet.")


def register_macos_tools(registry) -> None:
    """Register all native macOS & cross-platform Windows system automation tools."""
    registry.register(
        ToolDefinition(
            name="manage_application",
            description=(
                "Open, switch to, minimize, close running macOS applications, or list running/installed apps "
                "(supports all apps in /Applications, /System/Applications such as Notes, App Store, System Settings, Utilities, and aliases like VS Code or Chrome)."
            ),
            parameters_model=ManageAppArgs,
            handler=_handle_manage_app,
            risk_evaluator=lambda a: RiskLevel.CONFIRMATION_REQUIRED if a.action == "close" else RiskLevel.SAFE,
            summary_builder=lambda a: f"Quit macOS application '{a.app_name}'",
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="open_item",
            description="Open a direct website URL (e.g. https://www.youtube.com), authorized local file, or folder in macOS. Optionally specify app_name (e.g. 'Google Chrome', 'Safari'). Use this for opening specific websites instead of web_search.",
            parameters_model=OpenItemArgs,
            handler=_handle_open_item,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="system_audio_display",
            description=(
                "Get or set macOS system volume (0-100%, volume_up, volume_down, mute, unmute) "
                "and display brightness (get_brightness, set_brightness 0-100%, brightness_up, brightness_down)."
            ),
            parameters_model=SystemAudioDisplayArgs,
            handler=_handle_audio_display,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="get_system_info",
            description="Retrieve live macOS CPU usage, RAM, disk storage, and battery status.",
            parameters_model=SystemInfoArgs,
            handler=_handle_system_info,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="media_control",
            description="Control media playback (play, pause, play_pause, next, previous, play_song, list_songs), optionally targeting 'Spotify' or 'Music'. Use action='play_song' with query='<song or artist>' to search and play a specific song on Spotify.",
            parameters_model=MediaControlArgs,
            handler=_handle_media_control,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="window_shortcut",
            description="Manage the frontmost macOS window (minimize, zoom, hide) or send a keyboard shortcut.",
            parameters_model=WindowShortcutArgs,
            handler=_handle_window_shortcut,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="power_action",
            description="Lock screen, sleep, sleep display, sign out, or request shutdown/restart.",
            parameters_model=PowerActionArgs,
            handler=_handle_power_action,
            risk_evaluator=lambda a: RiskLevel.CONFIRMATION_REQUIRED if a.action in ("shutdown", "restart", "sign_out") else RiskLevel.SAFE,
            summary_builder=lambda a: (
                f"{a.action.replace('_', ' ').capitalize()} may interrupt your current work. Would you like me to continue?"
            ),
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="open_system_settings",
            description="Open an allowlisted Windows Settings URI or macOS System Settings pane without mutating settings.",
            parameters_model=OpenSettingsArgs,
            handler=_handle_open_system_settings,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="capture_screenshot",
            description="Capture a macOS screenshot and save it to an authorized folder (Desktop by default).",
            parameters_model=ScreenshotArgs,
            handler=_handle_screenshot,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )
    registry.register(
        ToolDefinition(
            name="system_connectivity",
            description=(
                "Control or check macOS Wi-Fi, Bluetooth, AirDrop (everyone, contacts_only, off), and Dark Mode "
                "(turn on/off/status cleanly with live verification)."
            ),
            parameters_model=SystemConnectivityArgs,
            handler=_handle_system_connectivity,
            risk_level=RiskLevel.SAFE,
            category="macos",
        )
    )
