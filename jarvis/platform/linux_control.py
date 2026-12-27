"""Linux application discovery, safe launching, and system controls (X11/Wayland/PipeWire/PulseAudio/NetworkManager)."""

from __future__ import annotations

import asyncio
import configparser
import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.parse
from dataclasses import dataclass
from datetime import datetime
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import psutil

from jarvis.platform.detection import detect_linux_session_metadata
from jarvis.tools.security import BlockedActionError, validate_path


_LINUX_ALIAS_MAP: Dict[str, Tuple[str, ...]] = {
    "chrome": ("Google Chrome", "google-chrome", "chromium", "Chromium"),
    "google chrome": ("Google Chrome", "google-chrome"),
    "browser": ("Google Chrome", "Firefox", "Chromium"),
    "firefox": ("Firefox", "Mozilla Firefox", "firefox"),
    "vscode": ("Visual Studio Code", "Code", "code"),
    "vs code": ("Visual Studio Code", "Code", "code"),
    "code editor": ("Visual Studio Code", "Code", "Sublime Text", "Gedit"),
    "terminal": ("GNOME Terminal", "Terminal", "Konsole", "Alacritty", "Kitty", "xfce4-terminal"),
    "files": ("Files", "Nautilus", "Dolphin", "Thunar", "PCManFM"),
    "file manager": ("Files", "Nautilus", "Dolphin", "Thunar"),
    "calculator": ("Calculator", "GNOME Calculator", "KCalc", "galculator"),
    "text editor": ("Text Editor", "Gedit", "Kate", "Mousepad", "GNOME Text Editor"),
    "settings": ("Settings", "GNOME Control Center", "System Settings", "Xfce Settings"),
    "spotify": ("Spotify", "spotify"),
    "vlc": ("VLC media player", "VLC", "vlc"),
    "discord": ("Discord", "discord"),
    "telegram": ("Telegram Desktop", "Telegram"),
}

_PROTECTED_PROCESS_NAMES = frozenset(
    {"systemd", "init", "gnome-shell", "kwin_wayland", "kwin_x11", "xorg", "wayland", "dbus-daemon", "pipewire"}
)


@dataclass(frozen=True)
class LinuxDesktopApp:
    """Parsed XDG `.desktop` entry."""

    desktop_id: str
    name: str
    exec_cmd: str
    binary: str
    path: Path
    generic_name: str = ""
    categories: Tuple[str, ...] = ()
    terminal: bool = False


def _default_xdg_app_dirs() -> List[Path]:
    xdg_data_home = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    candidates = [
        xdg_data_home / "applications",
        Path("/usr/local/share/applications"),
        Path("/usr/share/applications"),
        Path("/var/lib/flatpak/exports/share/applications"),
        Path.home() / ".local" / "share" / "flatpak" / "exports" / "share" / "applications",
        Path("/var/lib/snapd/desktop/applications"),
    ]
    seen: set[str] = set()
    out: List[Path] = []
    for p in candidates:
        key = str(p)
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _strip_field_codes(exec_raw: str) -> List[str]:
    """Strip XDG desktop entry `%u/%U/%f/%F/%i/%c/%k` placeholders cleanly without shell evaluation."""
    if not exec_raw:
        return []
    try:
        tokens = shlex.split(exec_raw)
    except ValueError:
        tokens = exec_raw.split()
    cleaned: List[str] = []
    skip_next = False
    for tok in tokens:
        if skip_next:
            skip_next = False
            continue
        if tok == "%i":
            continue
        if re.fullmatch(r"%[fFuUdDnNickvm]", tok):
            continue
        cleaned.append(re.sub(r"%[fFuUdDnNickvm]", "", tok))
    return [t for t in cleaned if t]


def parse_desktop_file(path: Path) -> Optional[LinuxDesktopApp]:
    """Parse one `.desktop` file safely; return None if hidden, malformed, or non-app."""
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            parser.read_file(fh)
    except (OSError, configparser.Error):
        return None
    if not parser.has_section("Desktop Entry"):
        return None
    sec = parser["Desktop Entry"]
    if sec.get("Type", "").strip() != "Application":
        return None
    if sec.get("NoDisplay", "").strip().lower() == "true":
        return None
    if sec.get("Hidden", "").strip().lower() == "true":
        return None
    name = sec.get("Name", "").strip()
    exec_raw = sec.get("Exec", "").strip()
    if not name or not exec_raw:
        return None
    argv = _strip_field_codes(exec_raw)
    if not argv:
        return None
    binary = os.path.basename(argv[0])
    cats = tuple(c.strip() for c in sec.get("Categories", "").split(";") if c.strip())
    return LinuxDesktopApp(
        desktop_id=path.name,
        name=name,
        exec_cmd=exec_raw,
        binary=binary,
        path=path,
        generic_name=sec.get("GenericName", "").strip(),
        categories=cats,
        terminal=sec.get("Terminal", "").strip().lower() == "true",
    )


def _clean_linux_app_query(raw: str) -> str:
    txt = str(raw or "").strip().strip("\"'")
    txt = re.sub(r"^(?:open|launch|start|run|close|quit|switch\s+to)\s+", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s+(?:kholo|chalao|open\s+karo|band\s+karo)$", "", txt, flags=re.IGNORECASE)
    return txt.strip()


def _exec_sync(
    argv: Sequence[str],
    *,
    timeout: float = 8.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class LinuxAppController:
    """Manages XDG `.desktop` app discovery, launching, switching, and `xdg-open` safely on Linux."""

    def __init__(
        self,
        *,
        app_dirs_provider: Optional[Callable[[], List[Path]]] = None,
        which_fn: Callable[[str], Optional[str]] = shutil.which,
        spawn_fn: Optional[Callable[[Sequence[str]], Any]] = None,
        run_fn: Callable[..., subprocess.CompletedProcess[str]] = _exec_sync,
        process_iter_fn: Callable[[Sequence[str]], Iterable[Any]] = psutil.process_iter,
        cache_ttl_sec: float = 120.0,
    ) -> None:
        self._app_dirs_provider = app_dirs_provider or _default_xdg_app_dirs
        self._which = which_fn
        self._spawn = spawn_fn or self._default_spawn
        self._run = run_fn
        self._process_iter = process_iter_fn
        self._cache_ttl = float(cache_ttl_sec)
        self._cache: List[LinuxDesktopApp] = []
        self._cache_ts: float = 0.0

    @staticmethod
    def _default_spawn(argv: Sequence[str]) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            list(argv),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    def invalidate_cache(self) -> None:
        self._cache = []
        self._cache_ts = 0.0

    def discover_apps(self, *, refresh: bool = False) -> List[LinuxDesktopApp]:
        now = time.monotonic()
        if not refresh and self._cache and (now - self._cache_ts) < self._cache_ttl:
            return list(self._cache)
        by_id: Dict[str, LinuxDesktopApp] = {}
        for directory in self._app_dirs_provider():
            if not directory.is_dir():
                continue
            try:
                entries = sorted(directory.glob("*.desktop"))
            except OSError:
                continue
            for entry in entries:
                parsed = parse_desktop_file(entry)
                if parsed is not None and parsed.desktop_id not in by_id:
                    by_id[parsed.desktop_id] = parsed
        self._cache = sorted(by_id.values(), key=lambda a: a.name.lower())
        self._cache_ts = now
        return list(self._cache)

    def resolve_app(self, query: str) -> Optional[LinuxDesktopApp]:
        clean = _clean_linux_app_query(query)
        if not clean:
            return None
        apps = self.discover_apps()
        low = clean.lower()

        candidates: List[str] = [clean]
        if low in _LINUX_ALIAS_MAP:
            candidates.extend(_LINUX_ALIAS_MAP[low])

        # Exact name, desktop_id stem, or binary match first
        for cand in candidates:
            cl = cand.lower()
            for app in apps:
                stem = app.desktop_id.removesuffix(".desktop").lower()
                if cl in (app.name.lower(), stem, app.binary.lower()):
                    return app

        # Substring match across app names / generic names
        for cand in candidates:
            cl = cand.lower()
            for app in apps:
                if cl in app.name.lower() or (app.generic_name and cl == app.generic_name.lower()):
                    return app

        # Conservative fuzzy match
        names = [a.name for a in apps]
        close = get_close_matches(clean, names, n=1, cutoff=0.72)
        if close:
            target = close[0].lower()
            for app in apps:
                if app.name.lower() == target:
                    return app
        return None

    def suggest_apps(self, query: str, limit: int = 3) -> List[str]:
        clean = _clean_linux_app_query(query)
        if not clean:
            return []
        names = [a.name for a in self.discover_apps()]
        return get_close_matches(clean, names, n=limit, cutoff=0.45)

    def is_app_running(self, app: Optional[LinuxDesktopApp], fallback_name: str = "") -> bool:
        targets = set()
        if app is not None:
            if app.binary:
                targets.add(app.binary.lower())
            targets.add(app.name.lower())
        if fallback_name:
            targets.add(fallback_name.strip().lower())
        if not targets:
            return False
        try:
            for proc in self._process_iter(["name", "cmdline"]):
                info = getattr(proc, "info", {}) or {}
                pname = str(info.get("name") or "").lower()
                if pname in targets:
                    return True
                cmd = " ".join(str(x).lower() for x in (info.get("cmdline") or []))
                if any(t and t in cmd for t in targets):
                    return True
        except Exception:
            return False
        return False

    def list_running_windows(self) -> Dict[str, Any]:
        ds, de = detect_linux_session_metadata()
        windows: List[Dict[str, str]] = []
        if ds == "x11" and self._which("wmctrl"):
            try:
                res = self._run(["wmctrl", "-l"], timeout=3.0)
                if res.returncode == 0:
                    for line in res.stdout.splitlines():
                        parts = line.split(None, 3)
                        if len(parts) == 4:
                            windows.append({"id": parts[0], "desktop": parts[1], "title": parts[3].strip()})
            except Exception:
                pass
        procs: List[str] = []
        seen: set[str] = set()
        try:
            for proc in self._process_iter(["name", "username"]):
                info = getattr(proc, "info", {}) or {}
                pname = str(info.get("name") or "").strip()
                if pname and pname.lower() not in _PROTECTED_PROCESS_NAMES and pname not in seen:
                    seen.add(pname)
                    procs.append(pname)
        except Exception:
            pass
        return {
            "session_type": ds,
            "desktop_environment": de,
            "windows": windows[:60],
            "processes": sorted(procs, key=str.lower)[:80],
            "wayland_limited": (ds == "wayland"),
        }

    async def manage_app(
        self,
        *,
        action: str,
        app_name: Optional[str] = None,
        new_window: bool = False,
    ) -> Dict[str, Any]:
        ds, de = detect_linux_session_metadata()

        if action == "list":
            listing = await asyncio.to_thread(self.list_running_windows)
            titles = [w["title"] for w in listing["windows"] if w.get("title")]
            if titles:
                return {
                    "success": True,
                    "verified": True,
                    "output": f"Open Linux X11 windows ({len(titles)}): {', '.join(titles[:30])}",
                    "data": listing,
                }
            note = " (Wayland restricts global window titles; showing user processes)" if ds == "wayland" else ""
            procs = listing["processes"]
            return {
                "success": True,
                "verified": True,
                "output": f"Running Linux processes ({len(procs)}){note}: {', '.join(procs[:40])}",
                "data": listing,
            }

        if action == "list_installed":
            apps = await asyncio.to_thread(self.discover_apps, refresh=True)
            names = [a.name for a in apps]
            return {
                "success": True,
                "verified": True,
                "output": f"Installed Linux desktop apps ({len(names)}): {', '.join(names[:80])}",
                "data": {"apps": names, "count": len(names), "session_type": ds, "desktop_environment": de},
            }

        if not app_name or not app_name.strip():
            return {"success": False, "verified": False, "output": "app_name is required.", "error": "Missing app_name"}

        raw_name = _clean_linux_app_query(app_name)
        resolved = await asyncio.to_thread(self.resolve_app, raw_name)
        if resolved is None:
            # Refresh cache once in case the app was just installed
            await asyncio.to_thread(self.discover_apps, refresh=True)
            resolved = await asyncio.to_thread(self.resolve_app, raw_name)

        if action == "check_available":
            if resolved is None:
                sugs = await asyncio.to_thread(self.suggest_apps, raw_name)
                hint = f" Closest matches: {', '.join(sugs)}." if sugs else ""
                return {
                    "success": False,
                    "verified": True,
                    "output": f"Application '{raw_name}' is not installed on this Linux system.{hint}",
                    "error": f"{raw_name} not installed",
                    "data": {"installed": False, "suggestions": sugs, "session_type": ds},
                }
            running = await asyncio.to_thread(self.is_app_running, resolved, raw_name)
            return {
                "success": True,
                "verified": True,
                "output": f"{resolved.name} is {'installed and running' if running else 'installed (not running)'}.",
                "data": {
                    "installed": True,
                    "running": running,
                    "app_name": resolved.name,
                    "desktop_id": resolved.desktop_id,
                    "path": str(resolved.path),
                },
            }

        if action == "open":
            if resolved is not None and not new_window:
                already = await asyncio.to_thread(self.is_app_running, resolved, raw_name)
                if already:
                    if ds == "x11" and self._which("wmctrl"):
                        await asyncio.to_thread(self._run, ["wmctrl", "-a", resolved.name], timeout=3.0)
                    return {
                        "success": True,
                        "verified": True,
                        "output": f"{resolved.name} is already open and ready.",
                        "data": {
                            "app_name": resolved.name,
                            "running": True,
                            "already_running": True,
                            "desktop_id": resolved.desktop_id,
                            "path": str(resolved.path),
                        },
                    }

            if resolved is None:
                # Safe direct binary fallback only if binary resolves unambiguously on PATH
                bin_path = self._which(raw_name.lower())
                if not bin_path:
                    sugs = await asyncio.to_thread(self.suggest_apps, raw_name)
                    hint = f" Did you mean: {', '.join(sugs)}?" if sugs else ""
                    return {
                        "success": False,
                        "verified": False,
                        "output": f"Could not find Linux application '{raw_name}'.{hint}",
                        "error": f"{raw_name} not found",
                        "data": {"app_name": raw_name, "suggestions": sugs},
                    }
                await asyncio.to_thread(self._spawn, [bin_path])
                return {
                    "success": True,
                    "verified": True,
                    "output": f"Opened {raw_name}.",
                    "data": {"app_name": raw_name, "binary": bin_path},
                }

            argv: List[str]
            if self._which("gio"):
                argv = ["gio", "launch", str(resolved.path)]
            elif self._which("gtk-launch"):
                argv = ["gtk-launch", resolved.desktop_id]
            else:
                argv = _strip_field_codes(resolved.exec_cmd)
                if not argv:
                    return {
                        "success": False,
                        "verified": False,
                        "output": f"Desktop entry for '{resolved.name}' has no executable command.",
                        "error": "Empty Exec",
                    }

            try:
                await asyncio.to_thread(self._spawn, argv)
            except Exception as exc:
                return {
                    "success": False,
                    "verified": False,
                    "output": f"Failed to launch {resolved.name}: {exc}",
                    "error": str(exc),
                }

            await asyncio.sleep(0.25)
            running = await asyncio.to_thread(self.is_app_running, resolved, raw_name)
            return {
                "success": True,
                "verified": bool(running),
                "output": f"Opened {resolved.name}.",
                "data": {
                    "app_name": resolved.name,
                    "running": bool(running),
                    "desktop_id": resolved.desktop_id,
                    "path": str(resolved.path),
                },
            }

        if action == "switch":
            target_name = resolved.name if resolved else raw_name
            if ds == "x11" and self._which("wmctrl"):
                res = await asyncio.to_thread(self._run, ["wmctrl", "-a", target_name], timeout=3.0)
                if res.returncode == 0:
                    return {"success": True, "verified": True, "output": f"Switched to {target_name}."}
            return {
                "success": False,
                "verified": False,
                "output": f"Window switching for '{target_name}' requires X11 wmctrl support (session: {ds}).",
                "error": "Window focus restricted on current Linux session",
            }

        if action == "close":
            target_name = resolved.name if resolved else raw_name
            if ds == "x11" and self._which("wmctrl"):
                res = await asyncio.to_thread(self._run, ["wmctrl", "-c", target_name], timeout=3.0)
                if res.returncode == 0:
                    return {"success": True, "verified": True, "output": f"Requested graceful close for {target_name}."}
            bin_target = (resolved.binary if resolved else raw_name).lower()
            if bin_target in _PROTECTED_PROCESS_NAMES:
                return {
                    "success": False,
                    "verified": False,
                    "output": f"Refused to terminate protected system process '{bin_target}'.",
                    "error": "Protected process",
                }
            closed_count = 0
            for proc in self._process_iter(["name"]):
                info = getattr(proc, "info", {}) or {}
                if str(info.get("name") or "").lower() == bin_target:
                    try:
                        proc.terminate()
                        closed_count += 1
                    except Exception:
                        pass
            if closed_count > 0:
                return {
                    "success": True,
                    "verified": True,
                    "output": f"Sent terminate signal to {target_name} ({closed_count} process).",
                }
            return {
                "success": False,
                "verified": False,
                "output": f"No running process found for '{target_name}'.",
                "error": "Process not running",
            }

        return {
            "success": False,
            "verified": False,
            "output": f"Window action '{action}' is unsupported on Linux ({ds}).",
            "error": "Unsupported action on Linux",
        }

    async def open_item(
        self,
        *,
        target: str,
        app_name: Optional[str] = None,
        reveal_in_folder: bool = False,
        authorized_roots: Optional[Sequence[Path]] = None,
    ) -> Dict[str, Any]:
        target_str = target.strip()
        if "." in target_str and " " not in target_str and not target_str.startswith(("/", "~", "http://", "https://", "file://")):
            if not Path(os.path.expanduser(target_str)).exists():
                target_str = f"https://{target_str}"

        parsed = urllib.parse.urlsplit(target_str)
        if parsed.scheme and parsed.scheme.lower() not in ("", "http", "https"):
            raise BlockedActionError(f"Blocked unsupported URL scheme '{parsed.scheme}:' in open_item.")
        if parsed.username or parsed.password:
            raise BlockedActionError("URLs containing embedded credentials are blocked in open_item.")

        resolved_app: Optional[LinuxDesktopApp] = None
        if app_name:
            resolved_app = await asyncio.to_thread(self.resolve_app, app_name)
            if resolved_app is None:
                return {
                    "success": False,
                    "verified": False,
                    "output": f"Application '{app_name}' is not installed on this Linux system.",
                    "error": f"{app_name} unavailable",
                }

        if target_str.startswith(("http://", "https://")):
            if resolved_app is not None:
                argv = _strip_field_codes(resolved_app.exec_cmd)
                argv.append(target_str)
            else:
                opener = self._which("xdg-open")
                if not opener:
                    return {"success": False, "verified": False, "output": "xdg-open utility is not available.", "error": "Missing xdg-open"}
                argv = [opener, target_str]
            await asyncio.to_thread(self._spawn, argv)
            return {
                "success": True,
                "verified": True,
                "output": f"Opened URL{' in ' + resolved_app.name if resolved_app else ''}: {target_str}",
                "data": {"url": target_str, "app_name": resolved_app.name if resolved_app else None},
            }

        resolved_path = validate_path(target_str, authorized_roots=authorized_roots, must_exist=True)
        open_target = str(resolved_path.parent if reveal_in_folder else resolved_path)
        if resolved_app is not None and not reveal_in_folder:
            argv = _strip_field_codes(resolved_app.exec_cmd)
            argv.append(open_target)
        else:
            opener = self._which("xdg-open")
            if not opener:
                return {"success": False, "verified": False, "output": "xdg-open utility is not available.", "error": "Missing xdg-open"}
            argv = [opener, open_target]

        await asyncio.to_thread(self._spawn, argv)
        verb = "Revealed folder containing" if reveal_in_folder else "Opened"
        return {
            "success": True,
            "verified": True,
            "output": f"{verb}: {resolved_path}",
            "data": {"path": str(resolved_path), "app_name": resolved_app.name if resolved_app else None},
        }


class LinuxSystemController:
    """Native Linux system controls with PipeWire/PulseAudio/ALSA, sysfs backlight, NetworkManager, and Wayland/X11."""

    def __init__(
        self,
        *,
        which_fn: Callable[[str], Optional[str]] = shutil.which,
        run_fn: Callable[..., subprocess.CompletedProcess[str]] = _exec_sync,
        backlight_root: Path = Path("/sys/class/backlight"),
        power_supply_root: Path = Path("/sys/class/power_supply"),
    ) -> None:
        self._which = which_fn
        self._run = run_fn
        self._backlight_root = backlight_root
        self._power_supply_root = power_supply_root

    def get_volume_state(self) -> Tuple[Optional[int], bool, str, Optional[str]]:
        if self._which("wpctl"):
            res = self._run(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"], timeout=3.0)
            if res.returncode == 0:
                m = re.search(r"Volume:\s*([0-9]+(?:\.[0-9]+)?)", res.stdout)
                if m:
                    vol = max(0, min(100, int(round(float(m.group(1)) * 100.0))))
                    muted = "[MUTED]" in res.stdout
                    return vol, muted, "pipewire", None
        if self._which("pactl"):
            v_res = self._run(["pactl", "get-sink-volume", "@DEFAULT_SINK@"], timeout=3.0)
            m_res = self._run(["pactl", "get-sink-mute", "@DEFAULT_SINK@"], timeout=3.0)
            if v_res.returncode == 0:
                m = re.search(r"(\d+)%", v_res.stdout)
                if m:
                    vol = max(0, min(100, int(m.group(1))))
                    muted = "yes" in (m_res.stdout or "").lower()
                    return vol, muted, "pulseaudio", None
        if self._which("amixer"):
            res = self._run(["amixer", "get", "Master"], timeout=3.0)
            if res.returncode == 0:
                m = re.search(r"\[(\d+)%\]", res.stdout)
                if m:
                    vol = max(0, min(100, int(m.group(1))))
                    muted = "[off]" in res.stdout.lower()
                    return vol, muted, "alsa", None
        return None, False, "none", "No supported Linux audio control utility (wpctl, pactl, or amixer) found."

    def set_volume_percent(self, percent: int) -> Tuple[bool, str, Optional[int], bool]:
        pct = max(0, min(100, int(percent)))
        if self._which("wpctl"):
            r1 = self._run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{pct}%"], timeout=3.0)
            if r1.returncode == 0:
                if pct > 0:
                    self._run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"], timeout=3.0)
                vol, muted, backend, _ = self.get_volume_state()
                return True, backend, vol if vol is not None else pct, muted
        if self._which("pactl"):
            r1 = self._run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{pct}%"], timeout=3.0)
            if r1.returncode == 0:
                if pct > 0:
                    self._run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], timeout=3.0)
                vol, muted, backend, _ = self.get_volume_state()
                return True, backend, vol if vol is not None else pct, muted
        if self._which("amixer"):
            r1 = self._run(["amixer", "sset", "Master", f"{pct}%"], timeout=3.0)
            if r1.returncode == 0:
                vol, muted, backend, _ = self.get_volume_state()
                return True, backend, vol if vol is not None else pct, muted
        return False, "none", None, False

    def set_mute(self, muted: bool) -> Tuple[bool, str, Optional[int], bool]:
        if self._which("wpctl"):
            res = self._run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1" if muted else "0"], timeout=3.0)
            if res.returncode == 0:
                vol, actual_mute, backend, _ = self.get_volume_state()
                return True, backend, vol, actual_mute
        if self._which("pactl"):
            res = self._run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1" if muted else "0"], timeout=3.0)
            if res.returncode == 0:
                vol, actual_mute, backend, _ = self.get_volume_state()
                return True, backend, vol, actual_mute
        if self._which("amixer"):
            res = self._run(["amixer", "sset", "Master", "mute" if muted else "unmute"], timeout=3.0)
            if res.returncode == 0:
                vol, actual_mute, backend, _ = self.get_volume_state()
                return True, backend, vol, actual_mute
        return False, "none", None, False

    def get_brightness_percent(self) -> Optional[int]:
        if self._which("brightnessctl"):
            res = self._run(["brightnessctl", "-m"], timeout=3.0)
            if res.returncode == 0:
                m = re.search(r",(\d+)%", res.stdout)
                if m:
                    return max(0, min(100, int(m.group(1))))
        if self._backlight_root.is_dir():
            for child in sorted(self._backlight_root.iterdir()):
                try:
                    cur = int((child / "brightness").read_text(encoding="utf-8").strip())
                    max_v = int((child / "max_brightness").read_text(encoding="utf-8").strip())
                    if max_v > 0:
                        return max(0, min(100, int(round((cur / max_v) * 100.0))))
                except OSError:
                    continue
                except ValueError:
                    continue
        return None

    def set_brightness_percent(self, percent: int) -> Tuple[Optional[int], Optional[str]]:
        pct = max(0, min(100, int(percent)))
        if self._which("brightnessctl"):
            res = self._run(["brightnessctl", "set", f"{pct}%"], timeout=3.0)
            if res.returncode == 0:
                readback = self.get_brightness_percent()
                return (readback if readback is not None else pct), None
            return None, res.stderr.strip() or "brightnessctl permission denied (add user to video group or use udev rule)."
        if self._backlight_root.is_dir():
            for child in sorted(self._backlight_root.iterdir()):
                try:
                    max_v = int((child / "max_brightness").read_text(encoding="utf-8").strip())
                    val = max(1, int(round((pct / 100.0) * max_v))) if pct > 0 else 0
                    (child / "brightness").write_text(str(val), encoding="utf-8")
                    readback = self.get_brightness_percent()
                    return (readback if readback is not None else pct), None
                except PermissionError:
                    return None, "Writing /sys/class/backlight requires brightnessctl or backlight udev permissions."
                except OSError:
                    continue
        return None, "Display brightness control is unavailable (no backlight interface detected)."

    async def handle_audio_display(
        self,
        *,
        action: str,
        level: Optional[int] = None,
        monitor_target: Optional[str] = None,
    ) -> Dict[str, Any]:
        _ = monitor_target
        if action == "get_volume":
            vol, muted, backend, err = await asyncio.to_thread(self.get_volume_state)
            if vol is None:
                return {"success": False, "verified": False, "output": err or "Audio unavailable.", "error": err}
            return {
                "success": True,
                "verified": True,
                "output": f"System volume is {vol}% (muted: {muted}, backend: {backend}).",
                "data": {"volume": vol, "muted": muted, "backend": backend},
            }

        if action in ("set_volume", "volume_up", "volume_down"):
            if action == "set_volume":
                if level is None:
                    return {"success": False, "verified": False, "output": "Volume level (0-100) is required."}
                target = max(0, min(100, int(level)))
            else:
                cur, _, _, err = await asyncio.to_thread(self.get_volume_state)
                if cur is None:
                    return {"success": False, "verified": False, "output": err or "Could not read current volume.", "error": err}
                step = level if level is not None else 10
                target = max(0, min(100, cur + (step if action == "volume_up" else -step)))

            ok, backend, final_vol, muted = await asyncio.to_thread(self.set_volume_percent, target)
            if not ok:
                return {"success": False, "verified": False, "output": "No supported Linux audio backend found.", "error": "Audio backend unavailable"}
            return {
                "success": True,
                "verified": True,
                "output": f"System volume set to {final_vol}% ({backend}).",
                "data": {"volume": final_vol, "muted": muted, "backend": backend},
            }

        if action in ("mute", "unmute"):
            want_mute = action == "mute"
            ok, backend, vol, actual = await asyncio.to_thread(self.set_mute, want_mute)
            if not ok:
                return {"success": False, "verified": False, "output": "Unable to change audio mute state.", "error": "Mute control unavailable"}
            return {
                "success": True,
                "verified": (actual == want_mute),
                "output": f"System audio {'muted' if want_mute else 'unmuted'} ({backend}).",
                "data": {"volume": vol, "muted": actual, "backend": backend},
            }

        if action == "get_brightness":
            cur = await asyncio.to_thread(self.get_brightness_percent)
            if cur is None:
                return {"success": False, "verified": False, "output": "Display brightness readout unavailable on this Linux display.", "error": "Brightness unavailable"}
            return {"success": True, "verified": True, "output": f"Display brightness is {cur}%.", "data": {"brightness": cur}}

        if action in ("set_brightness", "brightness_up", "brightness_down"):
            if action == "set_brightness":
                if level is None:
                    return {"success": False, "verified": False, "output": "Brightness level (0-100) is required."}
                target = max(0, min(100, int(level)))
            else:
                cur = await asyncio.to_thread(self.get_brightness_percent)
                if cur is None:
                    return {"success": False, "verified": False, "output": "Display brightness unavailable on this display.", "error": "Brightness unavailable"}
                step = level if level is not None else 10
                target = max(0, min(100, cur + (step if action == "brightness_up" else -step)))

            applied, err = await asyncio.to_thread(self.set_brightness_percent, target)
            if applied is None:
                return {"success": False, "verified": False, "output": err or "Brightness adjustment failed.", "error": err}
            return {"success": True, "verified": True, "output": f"Display brightness set to {applied}%.", "data": {"brightness": applied}}

        return {"success": False, "verified": False, "output": "Unsupported audio/display action."}

    async def handle_system_info(self, focus: Optional[str] = None) -> Dict[str, Any]:
        _ = focus
        ds, de = detect_linux_session_metadata()
        cpu = await asyncio.to_thread(psutil.cpu_percent, 0.1)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage("/")
        batt = psutil.sensors_battery()
        batt_str = "Unavailable"
        batt_data: Dict[str, Any] = {}
        if batt is not None:
            st = "charging" if batt.power_plugged else "on battery"
            batt_str = f"{batt.percent:.0f}% ({st})"
            batt_data = {"percent": round(batt.percent, 1), "plugged_in": bool(batt.power_plugged)}
        elif self._power_supply_root.is_dir():
            for entry in sorted(self._power_supply_root.glob("BAT*")):
                try:
                    cap = int((entry / "capacity").read_text(encoding="utf-8").strip())
                    status_txt = (entry / "status").read_text(encoding="utf-8").strip()
                    batt_str = f"{cap}% ({status_txt.lower()})"
                    batt_data = {"percent": cap, "status": status_txt}
                    break
                except OSError:
                    continue

        ram_used_gb = mem.used / (1024 ** 3)
        ram_total_gb = mem.total / (1024 ** 3)
        disk_free_gb = disk.free / (1024 ** 3)
        disk_total_gb = disk.total / (1024 ** 3)
        summary = (
            f"Linux ({ds}{', ' + de if de else ''}) — CPU: {cpu:.1f}% | "
            f"Memory: {ram_used_gb:.1f}/{ram_total_gb:.1f} GB ({mem.percent:.0f}%) | "
            f"Storage: {disk_free_gb:.1f}/{disk_total_gb:.1f} GB free | Battery: {batt_str}"
        )
        return {
            "success": True,
            "verified": True,
            "output": summary,
            "data": {
                "session_type": ds,
                "desktop_environment": de,
                "cpu_percent": cpu,
                "memory_percent": mem.percent,
                "memory_used_gb": round(ram_used_gb, 2),
                "memory_total_gb": round(ram_total_gb, 2),
                "disk_free_gb": round(disk_free_gb, 2),
                "disk_total_gb": round(disk_total_gb, 2),
                "battery": batt_data or batt_str,
            },
        }

    async def handle_connectivity(self, *, feature: str, action: str) -> Dict[str, Any]:
        feat = (feature or "").strip().lower()
        act = (action or "").strip().lower()

        if feat == "wifi":
            if not self._which("nmcli"):
                return {"success": False, "verified": False, "output": "NetworkManager (nmcli) is not available on this Linux system.", "error": "Missing nmcli"}
            if act == "status":
                r_state = await asyncio.to_thread(self._run, ["nmcli", "radio", "wifi"], timeout=3.0)
                enabled = "enabled" in (r_state.stdout or "").strip().lower()
                ssid = None
                if enabled:
                    r_ssid = await asyncio.to_thread(self._run, ["nmcli", "-t", "-f", "ACTIVE,SSID", "dev", "wifi"], timeout=3.0)
                    for line in (r_ssid.stdout or "").splitlines():
                        if line.startswith("yes:"):
                            ssid = line.split(":", 1)[1].strip() or None
                            break
                msg = f"Wi-Fi is {'on' if enabled else 'off'}" + (f" (connected to {ssid})" if ssid else "") + "."
                return {"success": True, "verified": True, "output": msg, "data": {"wifi": enabled, "ssid": ssid}}

            if act not in ("on", "off"):
                return {"success": False, "verified": False, "output": "Wi-Fi action must be 'on', 'off', or 'status'."}
            r_set = await asyncio.to_thread(self._run, ["nmcli", "radio", "wifi", act], timeout=4.0)
            if r_set.returncode != 0:
                err = r_set.stderr.strip() or "NetworkManager policy denied Wi-Fi toggle."
                return {"success": False, "verified": False, "output": err, "error": err}
            r_chk = await asyncio.to_thread(self._run, ["nmcli", "radio", "wifi"], timeout=3.0)
            enabled = "enabled" in (r_chk.stdout or "").strip().lower()
            want = act == "on"
            return {
                "success": enabled == want,
                "verified": enabled == want,
                "output": f"Wi-Fi turned {'on' if enabled else 'off'}.",
                "data": {"wifi": enabled},
            }

        if feat == "bluetooth":
            if act == "status":
                if self._which("bluetoothctl"):
                    res = await asyncio.to_thread(self._run, ["bluetoothctl", "show"], timeout=3.0)
                    if res.returncode == 0 and "Powered:" in res.stdout:
                        powered = "powered: yes" in res.stdout.lower()
                        return {"success": True, "verified": True, "output": f"Bluetooth is {'on' if powered else 'off'}.", "data": {"bluetooth": powered}}
                if self._which("rfkill"):
                    res = await asyncio.to_thread(self._run, ["rfkill", "list", "bluetooth"], timeout=3.0)
                    if res.returncode == 0 and res.stdout.strip():
                        blocked = "soft blocked: yes" in res.stdout.lower() or "hard blocked: yes" in res.stdout.lower()
                        return {"success": True, "verified": True, "output": f"Bluetooth is {'off' if blocked else 'on'}.", "data": {"bluetooth": not blocked}}
                return {"success": False, "verified": False, "output": "No Bluetooth control utility (bluetoothctl or rfkill) available.", "error": "Bluetooth unavailable"}

            if act not in ("on", "off"):
                return {"success": False, "verified": False, "output": "Bluetooth action must be 'on', 'off', or 'status'."}
            if self._which("bluetoothctl"):
                res = await asyncio.to_thread(self._run, ["bluetoothctl", "power", act], timeout=4.0)
                if res.returncode == 0:
                    return {"success": True, "verified": True, "output": f"Bluetooth turned {act}.", "data": {"bluetooth": act == "on"}}
            if self._which("rfkill"):
                verb = "unblock" if act == "on" else "block"
                res = await asyncio.to_thread(self._run, ["rfkill", verb, "bluetooth"], timeout=3.0)
                if res.returncode == 0:
                    return {"success": True, "verified": True, "output": f"Bluetooth turned {act}.", "data": {"bluetooth": act == "on"}}
            return {"success": False, "verified": False, "output": "Unable to change Bluetooth power state on this Linux system.", "error": "Bluetooth permission or tool missing"}

        return {
            "success": False,
            "verified": False,
            "output": f"Connectivity feature '{feature}' is not supported on Linux.",
            "error": "Unsupported feature on Linux",
        }

    async def handle_screenshot(
        self,
        *,
        filename: Optional[str] = None,
        directory: Optional[str] = None,
        mode: str = "fullscreen",
        display_index: int = 0,
        authorized_roots: Optional[Sequence[Path]] = None,
    ) -> Dict[str, Any]:
        _ = (mode, display_index)
        ds, _ = detect_linux_session_metadata()
        target_dir = validate_path(directory or str(Path.home() / "Pictures"), authorized_roots=authorized_roots)
        target_dir.mkdir(parents=True, exist_ok=True)
        name = filename or f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        if not name.lower().endswith(".png"):
            name += ".png"
        dest = validate_path(str(target_dir / os.path.basename(name)), authorized_roots=authorized_roots)

        cmd: Optional[List[str]] = None
        if ds == "wayland" and self._which("grim"):
            cmd = ["grim", str(dest)]
        elif self._which("scrot"):
            cmd = ["scrot", str(dest)]
        elif self._which("gnome-screenshot"):
            cmd = ["gnome-screenshot", "-f", str(dest)]
        elif self._which("grim"):
            cmd = ["grim", str(dest)]

        if cmd is None:
            hint = "Install 'grim' (Wayland) or 'scrot' (X11) for Linux screenshot capture."
            return {"success": False, "verified": False, "output": f"Screenshot failed: {hint}", "error": hint}

        res = await asyncio.to_thread(self._run, cmd, timeout=8.0)
        if res.returncode != 0 or not dest.is_file():
            err = res.stderr.strip() or f"Failed to capture screenshot on Linux ({ds})."
            return {"success": False, "verified": False, "output": f"Screenshot failed: {err}", "error": err}

        return {
            "success": True,
            "verified": True,
            "output": f"Screenshot saved to {dest}.",
            "data": {"path": str(dest), "session_type": ds, "tool": cmd[0]},
        }

    async def handle_open_settings(self, page: str) -> Dict[str, Any]:
        panel_map = {
            "display": "display",
            "sound": "sound",
            "wifi": "wifi",
            "bluetooth": "bluetooth",
            "battery": "power",
            "power": "power",
            "camera": "privacy",
            "microphone": "privacy",
            "accessibility": "universal-access",
            "apps": "applications",
        }
        panel = panel_map.get((page or "").strip().lower(), "privacy")
        if self._which("gnome-control-center"):
            subprocess.Popen(["gnome-control-center", panel], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            return {"success": True, "verified": True, "output": f"Opened GNOME Settings ({panel}).", "data": {"page": page, "panel": panel}}
        if self._which("systemsettings"):
            subprocess.Popen(["systemsettings"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            return {"success": True, "verified": True, "output": "Opened KDE System Settings.", "data": {"page": page}}
        if self._which("xfce4-settings-manager"):
            subprocess.Popen(["xfce4-settings-manager"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            return {"success": True, "verified": True, "output": "Opened Xfce Settings.", "data": {"page": page}}
        return {"success": False, "verified": False, "output": "Could not detect a Linux desktop settings app (GNOME/KDE/Xfce).", "error": "Settings app unavailable"}

    async def handle_power_action(self, action: str) -> Dict[str, Any]:
        if action == "lock_screen":
            if self._which("loginctl"):
                res = await asyncio.to_thread(self._run, ["loginctl", "lock-session"], timeout=4.0)
                if res.returncode == 0:
                    return {"success": True, "verified": True, "output": "Screen locked."}
            return {"success": False, "verified": False, "output": "Unable to lock Linux session (loginctl failed).", "error": "Lock unavailable"}
        if action in ("sleep", "sleep_display"):
            if self._which("systemctl"):
                res = await asyncio.to_thread(self._run, ["systemctl", "suspend"], timeout=5.0)
                if res.returncode == 0:
                    return {"success": True, "verified": True, "output": "System suspend initiated."}
            return {"success": False, "verified": False, "output": "System suspend is unavailable.", "error": "Suspend unavailable"}
        if action in ("shutdown", "restart"):
            if self._which("systemctl"):
                arg = "poweroff" if action == "shutdown" else "reboot"
                res = await asyncio.to_thread(self._run, ["systemctl", arg], timeout=5.0)
                if res.returncode == 0:
                    return {"success": True, "verified": True, "output": f"Linux {action} initiated."}
            return {"success": False, "verified": False, "output": f"System {action} unavailable."}
        return {"success": False, "verified": False, "output": f"Unsupported Linux power action '{action}'."}

    def get_clipboard_text(self) -> Tuple[Optional[str], Optional[str]]:
        ds, _ = detect_linux_session_metadata()
        if ds == "wayland" and self._which("wl-paste"):
            res = self._run(["wl-paste", "--no-newline"], timeout=2.5)
            if res.returncode == 0:
                return res.stdout, None
        if self._which("xclip"):
            res = self._run(["xclip", "-o", "-selection", "clipboard"], timeout=2.5)
            if res.returncode == 0:
                return res.stdout, None
        if self._which("xsel"):
            res = self._run(["xsel", "--clipboard", "--output"], timeout=2.5)
            if res.returncode == 0:
                return res.stdout, None
        return None, "Clipboard requires wl-clipboard (Wayland) or xclip/xsel (X11)."


_LINUX_APP_CONTROLLER: Optional[LinuxAppController] = None
_LINUX_SYSTEM_CONTROLLER: Optional[LinuxSystemController] = None


def get_linux_app_controller() -> LinuxAppController:
    global _LINUX_APP_CONTROLLER
    if _LINUX_APP_CONTROLLER is None:
        _LINUX_APP_CONTROLLER = LinuxAppController()
    return _LINUX_APP_CONTROLLER


def get_linux_system_controller() -> LinuxSystemController:
    global _LINUX_SYSTEM_CONTROLLER
    if _LINUX_SYSTEM_CONTROLLER is None:
        _LINUX_SYSTEM_CONTROLLER = LinuxSystemController()
    return _LINUX_SYSTEM_CONTROLLER
