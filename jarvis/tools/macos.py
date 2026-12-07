"""Native macOS automation tools (AppleScript, PyObjC/Quartz, and macOS utilities)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Literal, Optional

import psutil
from pydantic import BaseModel, Field

from jarvis.tools.registry import ToolContext, ToolDefinition, ToolResult
from jarvis.tools.security import BlockedActionError, RiskLevel, validate_path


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
    action: Literal["open", "close", "switch", "minimize", "list"]
    app_name: Optional[str] = Field(default=None, max_length=100)


class OpenItemArgs(BaseModel):
    target: str = Field(..., min_length=1, max_length=1000)
    app_name: Optional[str] = Field(default=None, max_length=100)


class SystemAudioDisplayArgs(BaseModel):
    action: Literal["get_volume", "set_volume", "mute", "unmute", "brightness_up", "brightness_down"]
    level: Optional[int] = Field(default=None, ge=0, le=100)


class SystemInfoArgs(BaseModel):
    include_processes: bool = False


class MediaControlArgs(BaseModel):
    action: Literal["play", "pause", "play_pause", "next", "previous", "play_song", "list_songs"]
    app_name: Optional[str] = Field(default=None, max_length=100)
    query: Optional[str] = Field(default=None, max_length=200)


class WindowShortcutArgs(BaseModel):
    action: Literal["minimize_front", "zoom_front", "hide_front", "shortcut"]
    key: Optional[str] = Field(default=None, max_length=16)
    modifiers: List[Literal["command", "shift", "option", "control"]] = Field(default_factory=list)


class PowerActionArgs(BaseModel):
    action: Literal["lock_screen", "sleep_display", "shutdown", "restart"]


class ScreenshotArgs(BaseModel):
    filename: Optional[str] = Field(default=None, max_length=120)
    directory: Optional[str] = Field(default=None, max_length=300)


# --- Handlers ---


async def _handle_manage_app(args: ManageAppArgs, ctx: ToolContext) -> ToolResult:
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

    if not args.app_name or not args.app_name.strip():
        return ToolResult(success=False, verified=False, output="app_name is required.", error="Missing app_name")

    app_name = args.app_name.strip().replace('"', "")
    if args.action == "open":
        res = await _run_exec(["open", "-a", app_name])
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=f"Could not open {app_name}: {res.stderr.strip()}", error=res.stderr)
        await asyncio.sleep(0.4)
        chk = await _run_applescript(f'application "{app_name}" is running')
        running = "true" in chk.stdout.lower()
        return ToolResult(
            success=True,
            verified=running,
            output=f"Opened {app_name}." if running else f"Launched {app_name}.",
            data={"app_name": app_name, "running": running},
        )

    if args.action == "switch":
        res = await _run_applescript(f'tell application "{app_name}" to activate')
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

    if args.action == "close":
        res = await _run_applescript(f'tell application "{app_name}" to quit')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output=f"Closed {app_name}.")

    return ToolResult(success=False, verified=False, output="Unsupported action.")


async def _handle_open_item(args: OpenItemArgs, ctx: ToolContext) -> ToolResult:
    target = args.target.strip()
    if "." in target and " " not in target and not target.startswith(("/", "~", "http://", "https://")):
        # Allow domain shorthands like "youtube.com" or "www.youtube.com"
        candidate_path = Path(os.path.expanduser(target))
        if not candidate_path.exists():
            target = f"https://{target}"

    if target.startswith(("http://", "https://")):
        cmd = ["open", "-a", args.app_name.strip(), target] if args.app_name else ["open", target]
        res = await _run_exec(cmd)
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        via = f" in {args.app_name.strip()}" if args.app_name else ""
        return ToolResult(success=True, output=f"Opened URL{via}: {target}", data={"url": target, "app_name": args.app_name})

    resolved = validate_path(target, authorized_roots=ctx.authorized_roots, must_exist=True)
    cmd = ["open", "-a", args.app_name.strip(), str(resolved)] if args.app_name else ["open", str(resolved)]
    res = await _run_exec(cmd)
    if res.returncode != 0:
        return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
    return ToolResult(success=True, output=f"Opened {resolved}.", data={"path": str(resolved)})


async def _handle_audio_display(args: SystemAudioDisplayArgs, ctx: ToolContext) -> ToolResult:
    if args.action == "get_volume":
        res = await _run_applescript("output volume of (get volume settings) & \",\" & output muted of (get volume settings)")
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        parts = res.stdout.strip().split(",")
        vol = parts[0].strip() if parts else "unknown"
        muted = parts[1].strip() if len(parts) > 1 else "false"
        return ToolResult(
            success=True,
            output=f"System volume is {vol}% (muted: {muted}).",
            data={"volume": vol, "muted": muted == "true"},
        )

    if args.action == "set_volume":
        if args.level is None:
            return ToolResult(success=False, verified=False, output="Volume level (0-100) is required.")
        res = await _run_applescript(f"set volume output volume {args.level}")
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        return ToolResult(success=True, output=f"System volume set to {args.level}%.", data={"volume": args.level})

    if args.action == "mute":
        res = await _run_applescript("set volume with output muted")
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        return ToolResult(success=True, output="System audio muted.")

    if args.action == "unmute":
        res = await _run_applescript("set volume without output muted")
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        return ToolResult(success=True, output="System audio unmuted.")

    if args.action in ("brightness_up", "brightness_down"):
        keycode = 144 if args.action == "brightness_up" else 145
        res = await _run_applescript(f'tell application "System Events" to key code {keycode}')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output=f"Adjusted display brightness ({args.action}).")

    return ToolResult(success=False, verified=False, output="Unsupported audio/display action.")


async def _handle_system_info(args: SystemInfoArgs, ctx: ToolContext) -> ToolResult:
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


def _lookup_music_library(query: str) -> Optional[Dict[str, str]]:
    """Find a matching saved track or playlist in config/music_library.json."""
    lib_path = Path("config/music_library.json")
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
    lib_path = Path("config/music_library.json")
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
        lib_path = Path("config/music_library.json")
        if not lib_path.is_file():
            return ToolResult(success=True, output="No saved songs in config/music_library.json.", data={"tracks": []})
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
    if args.action == "sleep_display":
        res = await _run_exec(["pmset", "displaysleepnow"])
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=res.stderr.strip(), error=res.stderr)
        return ToolResult(success=True, output="Display put to sleep.")

    if args.action == "lock_screen":
        res = await _run_applescript('tell application "System Events" to keystroke "q" using {control down, command down}')
        if res.returncode != 0:
            return ToolResult(success=False, verified=False, output=_format_macos_perm_hint(res.stderr), error=res.stderr)
        return ToolResult(success=True, output="Screen locked.")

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


def register_macos_tools(registry) -> None:
    """Register all native macOS automation tools."""
    registry.register(
        ToolDefinition(
            name="manage_application",
            description="Open, switch to, minimize, close, or list running macOS applications.",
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
            description="Get or set macOS system volume, mute/unmute audio, or adjust display brightness.",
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
            description="Lock screen, sleep display, or request shutdown/restart.",
            parameters_model=PowerActionArgs,
            handler=_handle_power_action,
            risk_evaluator=lambda a: RiskLevel.CONFIRMATION_REQUIRED if a.action in ("shutdown", "restart") else RiskLevel.SAFE,
            summary_builder=lambda a: f"Perform system {a.action}",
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
