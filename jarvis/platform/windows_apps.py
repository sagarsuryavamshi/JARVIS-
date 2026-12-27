"""Windows application discovery, confidence-aware resolution, fast native launch, and window lifecycle (Phase 12.2)."""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
import struct
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Dict, List, Literal, Optional, Protocol, Sequence, Tuple

logger = logging.getLogger("jarvis.platform.windows_apps")

AppType = Literal["win32_exe", "uwp_store", "shortcut", "system_app", "uri_app"]

_SHELL_INJECTION_RE = re.compile(r"(?:[;&|`<>]|\$\(|\r|\n|\x00)")
_AUMID_RE = re.compile(r"^[A-Za-z0-9._!+-]+$")
_URI_ALLOWLIST = frozenset({"ms-settings:"})
_UNSAFE_USER_PATH_RE = re.compile(r"^[A-Za-z]:\\|^\\\\")

BLOCKED_DOCUMENT_EXTENSIONS = frozenset(
    {
        ".exe", ".bat", ".cmd", ".ps1", ".psm1", ".psd1", ".vbs", ".vbe",
        ".js", ".jse", ".wsf", ".wsh", ".msi", ".msix", ".appx", ".lnk",
        ".url", ".scr", ".com", ".pif", ".cpl", ".hta", ".reg", ".dll",
    }
)

PROTECTED_WINDOWS_PROCESSES = frozenset(
    {
        "system",
        "registry",
        "smss.exe",
        "csrss.exe",
        "wininit.exe",
        "services.exe",
        "lsass.exe",
        "winlogon.exe",
        "dwm.exe",
        "svchost.exe",
        "fontdrvhost.exe",
        "sihost.exe",
        "taskhostw.exe",
        "runtimebroker.exe",
        "memory compression",
    }
)

_BACKGROUND_NOISE_PROCESSES = PROTECTED_WINDOWS_PROCESSES | frozenset(
    {
        "applicationframehost.exe",
        "textinputhost.exe",
        "shellexperiencehost.exe",
        "startmenuexperiencehost.exe",
        "searchhost.exe",
        "lockapp.exe",
        "ctfmon.exe",
        "conhost.exe",
        "dllhost.exe",
    }
)

_SENSITIVE_ADMIN_KEYS = frozenset(
    {
        "cmd",
        "commandprompt",
        "powershell",
        "windowspowershell",
        "regedit",
        "registryeditor",
        "taskmanager",
        "taskmgr",
        "diskpart",
        "controlpanel",
        "mmc",
        "gpedit",
        "secpol",
    }
)

DEFAULT_WINDOWS_APP_ALIASES: Dict[str, List[str]] = {
    "chrome": ["Google Chrome"],
    "google chrome": ["Google Chrome"],
    "edge": ["Microsoft Edge"],
    "microsoft edge": ["Microsoft Edge"],
    "msedge": ["Microsoft Edge"],
    "spotify": ["Spotify"],
    "sportify": ["Spotify"],
    "vs code": ["Visual Studio Code"],
    "vscode": ["Visual Studio Code"],
    "code": ["Visual Studio Code"],
    "android studio": ["Android Studio"],
    "whatsapp": ["WhatsApp"],
    "discord": ["Discord"],
    "telegram": ["Telegram", "Telegram Desktop"],
    "vlc": ["VLC", "VLC media player"],
    "word": ["Microsoft Word", "Word"],
    "ms word": ["Microsoft Word", "Word"],
    "excel": ["Microsoft Excel", "Excel"],
    "ms excel": ["Microsoft Excel", "Excel"],
    "powerpoint": ["Microsoft PowerPoint", "PowerPoint"],
    "ppt": ["Microsoft PowerPoint", "PowerPoint"],
    "calc": ["Calculator"],
    "calculator": ["Calculator"],
    "notepad": ["Notepad"],
    "explorer": ["File Explorer"],
    "file explorer": ["File Explorer"],
    "this pc": ["File Explorer"],
    "terminal": ["Windows Terminal"],
    "windows terminal": ["Windows Terminal"],
    "wt": ["Windows Terminal"],
    "settings": ["Settings"],
    "windows settings": ["Settings"],
    "paint": ["Paint"],
    "task manager": ["Task Manager"],
    "powershell": ["Windows PowerShell", "PowerShell"],
    "cmd": ["Command Prompt"],
}

_BROWSER_PRIORITY_NAMES = ("Google Chrome", "Microsoft Edge", "Mozilla Firefox", "Brave")


@dataclass(frozen=True)
class WindowsAppEntry:
    """Metadata describing a discovered Windows application or registered target."""

    name: str
    app_type: AppType
    executable_path: Optional[Path] = None
    shortcut_path: Optional[Path] = None
    aumid: str = ""
    arguments: Tuple[str, ...] = ()
    process_names: Tuple[str, ...] = ()
    priority: int = 5
    source: str = "registry"
    uri_target: str = ""
    aliases: Tuple[str, ...] = ()
    is_sensitive: bool = False

    def target_identity(self) -> str:
        if self.aumid:
            return f"aumid:{self.aumid.lower()}"
        if self.executable_path is not None:
            return f"exe:{str(self.executable_path).lower()}"
        if self.uri_target:
            return f"uri:{self.uri_target.lower()}"
        return f"name:{self.name.lower()}"


@dataclass(frozen=True)
class WindowsWindowInfo:
    """Normalized top-level window metadata for Windows lifecycle & verification."""

    window_id: int
    pid: int
    process_name: str
    app_name: str
    title: str
    visible: bool = True
    minimized: bool = False
    maximized: bool = False
    focused: bool = False
    x: float = 0.0
    y: float = 0.0
    width: float = 0.0
    height: float = 0.0


@dataclass
class WindowsAppResolution:
    """Confidence-aware application resolution outcome."""

    matched: Optional[WindowsAppEntry] = None
    ambiguous_candidates: List[WindowsAppEntry] = field(default_factory=list)
    confidence: float = 0.0
    suggestions: List[str] = field(default_factory=list)
    reason: str = ""


class Win32Backend(Protocol):
    """Abstract native Win32/Shell backend for clean testing & isolation on macOS/Linux."""

    def launch_exe(self, exe_path: Path, args: Sequence[str] = ()) -> Tuple[bool, Optional[int], str]:
        ...

    def launch_aumid(self, aumid: str) -> Tuple[bool, str]:
        ...

    def launch_uri(self, uri: str) -> Tuple[bool, str]:
        ...

    def open_path(self, target: Path, *, verb: str = "open", params: str = "") -> Tuple[bool, str]:
        ...

    def list_processes(self) -> List[Tuple[int, str]]:
        ...

    def list_windows(self) -> List[WindowsWindowInfo]:
        ...

    def show_window(self, hwnd: int, command: Literal["restore", "minimize", "maximize", "focus"]) -> bool:
        ...

    def close_window_graceful(self, hwnd: int) -> bool:
        ...


def normalize_win_app_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def clean_windows_app_query(query: str) -> str:
    cleaned = (query or "").strip().strip("\"'`.,!?")
    cleaned = re.sub(
        r"\s+(?:app|application|program|software|please|now|for me|on my pc|on windows|kholo|chalao|open karo|band karo)$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(r"^(?:the|my|an?)\s+", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def resolve_lnk_target_safely(lnk_path: Path) -> Optional[Path]:
    """Read target executable path from a Windows `.lnk` ShellLink binary without executing anything.

    Parses the MS-SHLLINK LocalBasePath / Unicode string data safely in pure Python when COM is unavailable.
    """
    try:
        raw = lnk_path.read_bytes()
    except OSError:
        return None
    if len(raw) < 76 or raw[:4] != b"\x4c\x00\x00\x00":
        return None
    flags = struct.unpack_from("<I", raw, 0x14)[0]
    offset = 76
    # HasLinkTargetIDList (0x01)
    if flags & 0x01:
        if offset + 2 > len(raw):
            return None
        id_list_size = struct.unpack_from("<H", raw, offset)[0]
        offset += 2 + id_list_size
    # HasLinkInfo (0x02)
    if flags & 0x02:
        if offset + 28 > len(raw):
            return None
        link_info_size, header_size, link_info_flags = struct.unpack_from("<III", raw, offset)
        if link_info_size >= 28 and (link_info_flags & 0x01):
            local_base_off = struct.unpack_from("<I", raw, offset + 16)[0]
            if local_base_off and offset + local_base_off < len(raw):
                end = raw.find(b"\x00", offset + local_base_off)
                if end > offset + local_base_off:
                    candidate = raw[offset + local_base_off : end].decode("mbcs" if os.name == "nt" else "latin-1", errors="ignore").strip()
                    if candidate.lower().endswith(".exe"):
                        return Path(candidate)
    return None


def validate_windows_launch_target(entry: WindowsAppEntry) -> Tuple[bool, str]:
    """Strict safety validation ensuring no shell metacharacters or unverified targets reach execution."""
    if _SHELL_INJECTION_RE.search(entry.name) or any(_SHELL_INJECTION_RE.search(a) for a in entry.arguments):
        return False, f"Blocked potentially unsafe characters in launch target '{entry.name}'."

    if entry.app_type == "uwp_store":
        if not entry.aumid or not _AUMID_RE.match(entry.aumid):
            return False, f"Invalid Microsoft Store AUMID for '{entry.name}'."
        return True, "ok"

    if entry.app_type == "uri_app":
        if entry.uri_target not in _URI_ALLOWLIST:
            return False, f"URI scheme '{entry.uri_target}' is not in the permitted system URI allowlist."
        return True, "ok"

    if entry.executable_path is None:
        return False, f"No executable target resolved for '{entry.name}'."

    exe_str = str(entry.executable_path)
    if _SHELL_INJECTION_RE.search(exe_str):
        return False, f"Blocked unsafe executable path characters for '{entry.name}'."
    if entry.executable_path.suffix.lower() not in (".exe", ".com"):
        return False, f"Refusing non-executable application target '{entry.executable_path.name}'."
    return True, "ok"


class NativeWin32Backend:
    """Live Windows implementation via lazy ctypes/Win32 APIs and psutil (never imported on macOS/Linux)."""

    def _windll(self) -> Tuple[Any, Any]:
        import ctypes

        return ctypes.windll.user32, ctypes.windll.shell32

    def launch_exe(self, exe_path: Path, args: Sequence[str] = ()) -> Tuple[bool, Optional[int], str]:
        if sys.platform != "win32":
            return False, None, "Native Windows execution requires Windows."
        try:
            detached = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
            proc = subprocess.Popen(
                [str(exe_path), *list(args)],
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=detached,
                close_fds=True,
            )
            return True, int(proc.pid), f"Launched {exe_path.name}"
        except OSError as exc:
            return False, None, str(exc)

    def launch_aumid(self, aumid: str) -> Tuple[bool, str]:
        if sys.platform != "win32":
            return False, "Native Windows UWP launch requires Windows."
        if not _AUMID_RE.match(aumid):
            return False, "Invalid AUMID."
        explorer = Path(os.environ.get("WINDIR") or r"C:\Windows") / "explorer.exe"
        try:
            subprocess.Popen(
                [str(explorer), f"shell:AppsFolder\\{aumid}"],
                shell=False,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                close_fds=True,
            )
            return True, f"Activated {aumid}"
        except OSError as exc:
            return False, str(exc)

    def launch_uri(self, uri: str) -> Tuple[bool, str]:
        if sys.platform != "win32":
            return False, "Native Windows URI launch requires Windows."
        if uri not in _URI_ALLOWLIST:
            return False, f"Disallowed URI '{uri}'."
        try:
            _, shell32 = self._windll()
            rc = int(shell32.ShellExecuteW(None, "open", uri, None, None, 1))
            if rc <= 32:
                return False, f"ShellExecuteW failed with code {rc}."
            return True, f"Opened {uri}"
        except Exception as exc:
            return False, str(exc)

    def open_path(self, target: Path, *, verb: str = "open", params: str = "") -> Tuple[bool, str]:
        if sys.platform != "win32":
            return False, "Native Windows file opening requires Windows."
        try:
            _, shell32 = self._windll()
            rc = int(shell32.ShellExecuteW(None, verb, str(target), params or None, str(target.parent), 1))
            if rc <= 32:
                return False, f"ShellExecuteW returned {rc} for {target}."
            return True, f"Opened {target}"
        except Exception as exc:
            return False, str(exc)

    def list_processes(self) -> List[Tuple[int, str]]:
        import psutil

        out: List[Tuple[int, str]] = []
        for proc in psutil.process_iter(attrs=["pid", "name"]):
            try:
                pid = int(proc.info.get("pid") or 0)
                name = str(proc.info.get("name") or "")
                if pid > 0 and name:
                    out.append((pid, name))
            except Exception:
                continue
        return out

    def list_windows(self) -> List[WindowsWindowInfo]:
        if sys.platform != "win32":
            return []
        import ctypes
        from ctypes import wintypes
        import psutil

        user32, _ = self._windll()
        pid_names: Dict[int, str] = {}
        for p in psutil.process_iter(attrs=["pid", "name"]):
            try:
                pid_names[int(p.info["pid"])] = str(p.info.get("name") or "")
            except Exception:
                pass

        fg_hwnd = int(user32.GetForegroundWindow() or 0)
        windows: List[WindowsWindowInfo] = []

        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = int(user32.GetWindowTextLengthW(hwnd))
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            pid_val = int(pid.value)
            pname = pid_names.get(pid_val, "")
            rect = wintypes.RECT()
            user32.GetWindowRect(hwnd, ctypes.byref(rect))
            w = float(rect.right - rect.left)
            h = float(rect.bottom - rect.top)
            if w < 50 or h < 40:
                return True
            windows.append(
                WindowsWindowInfo(
                    window_id=int(hwnd),
                    pid=pid_val,
                    process_name=pname,
                    app_name=Path(pname).stem if pname else title,
                    title=title,
                    visible=True,
                    minimized=bool(user32.IsIconic(hwnd)),
                    maximized=bool(user32.IsZoomed(hwnd)),
                    focused=int(hwnd) == fg_hwnd,
                    x=float(rect.left),
                    y=float(rect.top),
                    width=w,
                    height=h,
                )
            )
            return True

        user32.EnumWindows(WNDENUMPROC(_cb), 0)
        return windows

    def show_window(self, hwnd: int, command: Literal["restore", "minimize", "maximize", "focus"]) -> bool:
        if sys.platform != "win32":
            return False
        user32, _ = self._windll()
        sw_codes = {"restore": 9, "minimize": 6, "maximize": 3, "focus": 5}
        if command in ("focus", "restore") and user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        elif command in ("minimize", "maximize", "restore"):
            user32.ShowWindow(hwnd, sw_codes[command])
        if command in ("focus", "restore", "maximize"):
            try:
                user32.SetForegroundWindow(hwnd)
            except Exception:
                pass
        return True

    def close_window_graceful(self, hwnd: int) -> bool:
        if sys.platform != "win32":
            return False
        user32, _ = self._windll()
        WM_CLOSE = 0x0010
        return bool(user32.PostMessageW(hwnd, WM_CLOSE, 0, 0))


class WindowsAppIndex:
    """Cached index of Windows Win32 desktop apps, Start Menu shortcuts, UWP Store apps, and built-ins."""

    def __init__(
        self,
        *,
        discovery_provider: Optional[Callable[[], List[WindowsAppEntry]]] = None,
        uwp_provider: Optional[Callable[[], List[WindowsAppEntry]]] = None,
        cache_ttl_seconds: float = 30.0,
    ) -> None:
        self._discovery_provider = discovery_provider
        self._uwp_provider = uwp_provider
        self._cache_ttl = max(1.0, float(cache_ttl_seconds))
        self._cache: List[WindowsAppEntry] = []
        self._cache_ts: float = 0.0
        self._uwp_cached: Optional[List[WindowsAppEntry]] = None

    def invalidate(self) -> None:
        self._cache.clear()
        self._cache_ts = 0.0
        self._uwp_cached = None

    def _scan_registry_app_paths(self) -> List[WindowsAppEntry]:
        if sys.platform != "win32":
            return []
        import winreg

        entries: List[WindowsAppEntry] = []
        subkey = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
        for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
            try:
                with winreg.OpenKey(root, subkey) as key:
                    count = winreg.QueryInfoKey(key)[0]
                    for idx in range(count):
                        try:
                            name = winreg.EnumKey(key, idx)
                            with winreg.OpenKey(key, name) as app_k:
                                raw_val, _ = winreg.QueryValueEx(app_k, "")
                            exe_str = os.path.expandvars(str(raw_val or "").strip().strip('"'))
                            if not exe_str.lower().endswith(".exe"):
                                continue
                            exe_p = Path(exe_str)
                            if exe_p.is_file():
                                stem = Path(name).stem
                                entries.append(
                                    WindowsAppEntry(
                                        name=stem,
                                        app_type="win32_exe",
                                        executable_path=exe_p,
                                        process_names=(exe_p.name.lower(), exe_p.stem.lower()),
                                        priority=8,
                                        source="app_paths_registry",
                                    )
                                )
                        except OSError:
                            continue
            except OSError:
                continue
        return entries

    def _scan_start_menu(self) -> List[WindowsAppEntry]:
        if sys.platform != "win32":
            return []
        roots: List[Path] = []
        for env_key, suffix in (
            ("ProgramData", Path("Microsoft") / "Windows" / "Start Menu" / "Programs"),
            ("APPDATA", Path("Microsoft") / "Windows" / "Start Menu" / "Programs"),
        ):
            base = (os.environ.get(env_key) or "").strip()
            if base:
                cand = Path(base) / suffix
                if cand.is_dir():
                    roots.append(cand)

        entries: List[WindowsAppEntry] = []
        for root in roots:
            for item in root.rglob("*.lnk"):
                try:
                    rel_depth = len(item.relative_to(root).parts)
                    if rel_depth > 3:
                        continue
                except ValueError:
                    continue
                low_name = item.stem.lower()
                if any(skip in low_name for skip in ("uninstall", "readme", "help", "manual", "license", "documentation")):
                    continue
                target = resolve_lnk_target_safely(item)
                if target is None or not target.is_file() or target.suffix.lower() != ".exe":
                    continue
                entries.append(
                    WindowsAppEntry(
                        name=item.stem,
                        app_type="shortcut",
                        executable_path=target,
                        shortcut_path=item,
                        process_names=(target.name.lower(), target.stem.lower()),
                        priority=9,
                        source="start_menu",
                    )
                )
        return entries

    def _scan_uwp_apps(self) -> List[WindowsAppEntry]:
        if self._uwp_provider is not None:
            return list(self._uwp_provider())
        if self._uwp_cached is not None:
            return list(self._uwp_cached)
        if sys.platform != "win32":
            return []
        entries: List[WindowsAppEntry] = []
        try:
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", "Get-StartApps | ConvertTo-Json -Compress"],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw = json.loads(proc.stdout)
                items = raw if isinstance(raw, list) else [raw]
                for it in items:
                    if not isinstance(it, dict):
                        continue
                    name = str(it.get("Name") or "").strip()
                    appid = str(it.get("AppID") or "").strip()
                    if not name or not appid:
                        continue
                    if _AUMID_RE.match(appid) and "!" in appid:
                        entries.append(
                            WindowsAppEntry(
                                name=name,
                                app_type="uwp_store",
                                aumid=appid,
                                priority=8,
                                source="uwp_apps",
                            )
                        )
        except Exception:
            pass
        self._uwp_cached = list(entries)
        return entries

    def _scan_builtins(self) -> List[WindowsAppEntry]:
        if sys.platform != "win32":
            return []
        win_dir = Path(os.environ.get("WINDIR") or r"C:\Windows")
        sys32 = win_dir / "System32"
        local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "Microsoft" / "WindowsApps"

        candidates: List[Tuple[str, Path, Tuple[str, ...], bool]] = [
            ("File Explorer", win_dir / "explorer.exe", ("explorer.exe", "explorer"), False),
            ("Notepad", sys32 / "notepad.exe", ("notepad.exe", "notepad"), False),
            ("Calculator", sys32 / "calc.exe", ("calculatorapp.exe", "calculator.exe", "calc.exe"), False),
            ("Windows Terminal", local_app / "wt.exe", ("windowsterminal.exe", "wt.exe"), False),
            ("Task Manager", sys32 / "Taskmgr.exe", ("taskmgr.exe",), True),
            ("Command Prompt", sys32 / "cmd.exe", ("cmd.exe",), True),
            ("Windows PowerShell", sys32 / "WindowsPowerShell" / "v1.0" / "powershell.exe", ("powershell.exe",), True),
        ]
        out: List[WindowsAppEntry] = [
            WindowsAppEntry(
                name="Settings",
                app_type="uri_app",
                uri_target="ms-settings:",
                process_names=("systemsettings.exe",),
                priority=7,
                source="windows_builtin",
            )
        ]
        for app_name, exe_path, procs, sensitive in candidates:
            if exe_path.is_file():
                out.append(
                    WindowsAppEntry(
                        name=app_name,
                        app_type="system_app",
                        executable_path=exe_path,
                        process_names=procs,
                        priority=7 if not sensitive else 5,
                        source="windows_builtin",
                        is_sensitive=sensitive,
                    )
                )
        return out

    def discover(self, *, force_refresh: bool = False) -> List[WindowsAppEntry]:
        now = time.monotonic()
        if not force_refresh and self._cache and (now - self._cache_ts) <= self._cache_ttl:
            return list(self._cache)

        if self._discovery_provider is not None:
            raw_entries = list(self._discovery_provider())
        else:
            raw_entries = (
                self._scan_start_menu()
                + self._scan_registry_app_paths()
                + self._scan_uwp_apps()
                + self._scan_builtins()
            )

        dedup: Dict[str, WindowsAppEntry] = {}
        for item in raw_entries:
            ident = item.target_identity()
            existing = dedup.get(ident)
            if existing is None or item.priority > existing.priority:
                dedup[ident] = item

        ordered = sorted(dedup.values(), key=lambda e: (-e.priority, e.name.lower()))
        self._cache = ordered
        self._cache_ts = now
        return list(self._cache)


def _score_entry(terms: Sequence[str], entry: WindowsAppEntry, *, allow_fuzzy: bool, min_fuzzy: float) -> float:
    labels = [entry.name, *entry.aliases]
    if entry.executable_path is not None:
        labels.append(entry.executable_path.stem)
    best = 0.0
    for q in terms:
        q_low = q.lower().strip()
        q_norm = normalize_win_app_key(q)
        if not q_norm:
            continue
        for idx, lbl in enumerate(labels):
            l_low = lbl.lower().strip()
            l_norm = normalize_win_app_key(lbl)
            bias = 0.0 if idx == 0 else -0.005
            if q_low == l_low:
                best = max(best, 1.0 + bias)
            elif q_norm == l_norm:
                best = max(best, 0.98 + bias)
            elif l_low.startswith(q_low + " ") or l_low.startswith(q_low + "."):
                best = max(best, 0.94 + bias)
            elif q_low in l_low and len(q_norm) >= 4:
                best = max(best, 0.89 + bias)
            elif allow_fuzzy and len(q_norm) >= 4 and len(l_norm) >= 4:
                ratio = difflib.SequenceMatcher(None, q_norm, l_norm).ratio()
                if ratio >= min_fuzzy:
                    best = max(best, ratio * 0.86 + bias)
    if best > 0.0:
        best += min(0.02, max(0, entry.priority) * 0.002)
    return best


def resolve_windows_app(
    query: str,
    *,
    index: Optional[WindowsAppIndex] = None,
    preferred_editor: str = "Visual Studio Code",
    allow_fuzzy: bool = True,
    refresh_on_miss: bool = True,
    explicit_app_hint: bool = False,
) -> WindowsAppResolution:
    """Resolve user/voice application reference with confidence checks and ambiguity detection."""
    cleaned = clean_windows_app_query(query)
    if not cleaned:
        return WindowsAppResolution(reason="Empty application name.")

    idx = index or _DEFAULT_WINDOWS_INDEX
    low = cleaned.lower()
    norm = normalize_win_app_key(cleaned)

    search_terms: List[str] = [cleaned]
    if low in ("code editor", "editor", "my code editor", "ide"):
        search_terms.append(preferred_editor)
    elif low in DEFAULT_WINDOWS_APP_ALIASES:
        search_terms.extend(DEFAULT_WINDOWS_APP_ALIASES[low])
    else:
        for k, targets in DEFAULT_WINDOWS_APP_ALIASES.items():
            if normalize_win_app_key(k) == norm:
                search_terms.extend(targets)

    is_sensitive_query = norm in _SENSITIVE_ADMIN_KEYS
    min_fuzzy = 0.88 if is_sensitive_query else (0.78 if explicit_app_hint else 0.83)

    def _evaluate(entries: List[WindowsAppEntry]) -> WindowsAppResolution:
        scored: List[Tuple[float, WindowsAppEntry]] = []
        for entry in entries:
            sc = _score_entry(search_terms, entry, allow_fuzzy=allow_fuzzy and not is_sensitive_query, min_fuzzy=min_fuzzy)
            if is_sensitive_query and sc < 0.88:
                continue
            if entry.is_sensitive and sc < 0.88:
                continue
            if sc > 0.0:
                scored.append((sc, entry))
        if not scored:
            sugg = suggest_windows_apps(cleaned, entries=entries)
            return WindowsAppResolution(suggestions=sugg, reason=f"I couldn't find {cleaned} on this computer.")

        scored.sort(key=lambda pair: (-pair[0], pair[1].name.lower()))
        top_score, top_entry = scored[0]

        # Detect genuine ambiguity when multiple distinct applications tie closely without exact match winning cleanly
        if top_score < 0.99:
            near: List[WindowsAppEntry] = [top_entry]
            seen_ids = {top_entry.target_identity()}
            for sc, ent in scored[1:]:
                if (top_score - sc) <= 0.035 and ent.target_identity() not in seen_ids:
                    near.append(ent)
                    seen_ids.add(ent.target_identity())
            if len(near) >= 2:
                return WindowsAppResolution(
                    ambiguous_candidates=near[:4],
                    confidence=round(top_score, 3),
                    suggestions=[e.name for e in near[:4]],
                    reason=(
                        f"I found multiple applications matching '{cleaned}': "
                        + ", ".join(e.name for e in near[:4])
                        + ". Which one would you like to open?"
                    ),
                )

        return WindowsAppResolution(matched=top_entry, confidence=round(top_score, 3))

    apps = idx.discover()
    res = _evaluate(apps)
    if res.matched is None and not res.ambiguous_candidates and refresh_on_miss:
        apps = idx.discover(force_refresh=True)
        res = _evaluate(apps)
    return res


def suggest_windows_apps(
    query: str,
    *,
    entries: Optional[List[WindowsAppEntry]] = None,
    limit: int = 3,
) -> List[str]:
    cleaned = clean_windows_app_query(query)
    if not cleaned:
        return []
    q_norm = normalize_win_app_key(cleaned)
    scored: List[Tuple[float, str]] = []
    for entry in (entries if entries is not None else _DEFAULT_WINDOWS_INDEX.discover()):
        l_norm = normalize_win_app_key(entry.name)
        if not l_norm:
            continue
        ratio = difflib.SequenceMatcher(None, q_norm, l_norm).ratio()
        if q_norm and (q_norm in l_norm or ratio >= 0.45):
            scored.append((ratio, entry.name))
    scored.sort(key=lambda p: (-p[0], p[1].lower()))
    return [n for _, n in scored[:limit]]


def _match_windows_for_entry(
    entry: WindowsAppEntry,
    windows: List[WindowsWindowInfo],
    processes: List[Tuple[int, str]],
) -> Tuple[List[WindowsWindowInfo], List[int]]:
    target_procs = {p.lower() for p in entry.process_names}
    if entry.executable_path is not None:
        target_procs.add(entry.executable_path.name.lower())
        target_procs.add(entry.executable_path.stem.lower())
    target_norm = normalize_win_app_key(entry.name)

    matched_pids: set[int] = set()
    for pid, pname in processes:
        pl = pname.lower()
        pstem = Path(pl).stem.lower()
        if pl in target_procs or pstem in target_procs:
            matched_pids.add(pid)

    matched_wins: List[WindowsWindowInfo] = []
    for w in windows:
        pl = w.process_name.lower()
        pstem = Path(pl).stem.lower() if pl else ""
        title_norm = normalize_win_app_key(w.title)
        app_norm = normalize_win_app_key(w.app_name)
        if (
            w.pid in matched_pids
            or pl in target_procs
            or pstem in target_procs
            or (entry.app_type == "uwp_store" and (target_norm in title_norm or target_norm == app_norm))
        ):
            matched_wins.append(w)
            matched_pids.add(w.pid)

    return matched_wins, sorted(matched_pids)


def resolve_windows_known_folder(
    folder_name: str,
    *,
    env: Optional[Dict[str, str]] = None,
    shell_folders: Optional[Dict[str, str]] = None,
) -> Optional[Path]:
    """Resolve Documents, Downloads, Desktop, Pictures, Music, or Videos including OneDrive redirection."""
    key = (folder_name or "").strip().lower()
    folder_map = {
        "documents": ("Personal", "Documents"),
        "my documents": ("Personal", "Documents"),
        "downloads": ("{374DE290-123F-4565-9164-39C4925E467B}", "Downloads"),
        "my downloads": ("{374DE290-123F-4565-9164-39C4925E467B}", "Downloads"),
        "desktop": ("Desktop", "Desktop"),
        "pictures": ("My Pictures", "Pictures"),
        "photos": ("My Pictures", "Pictures"),
        "music": ("My Music", "Music"),
        "videos": ("My Video", "Videos"),
    }
    if key not in folder_map:
        return None
    reg_val_name, default_leaf = folder_map[key]
    environ = env if env is not None else dict(os.environ)

    if shell_folders is not None and reg_val_name in shell_folders:
        raw_sf = shell_folders[reg_val_name].strip()
        if raw_sf:
            return Path(str(PureWindowsPath(raw_sf)) if "\\" in raw_sf else raw_sf)

    if sys.platform == "win32" and shell_folders is None:
        try:
            import winreg

            sf_key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sf_key) as k:
                raw_reg, _ = winreg.QueryValueEx(k, reg_val_name)
            expanded = os.path.expandvars(str(raw_reg or "").strip())
            if expanded:
                return Path(expanded)
        except OSError:
            pass

    for od_key in ("OneDrive", "OneDriveCommercial"):
        od_root = (environ.get(od_key) or "").strip()
        if od_root and default_leaf in ("Documents", "Desktop", "Pictures"):
            cand = Path(str(PureWindowsPath(od_root) / default_leaf) if "\\" in od_root else str(Path(od_root) / default_leaf))
            if env is not None or cand.is_dir():
                return cand

    profile = (environ.get("USERPROFILE") or "").strip()
    if profile:
        if "\\" in profile or (len(profile) >= 2 and profile[1] == ":"):
            return Path(str(PureWindowsPath(profile) / default_leaf))
        return Path(profile) / default_leaf
    return Path.home() / default_leaf


class WindowsApplicationController:
    """Executes validated Windows discovery, launches, lifecycle actions, and folder/file opening."""

    def __init__(
        self,
        *,
        index: Optional[WindowsAppIndex] = None,
        backend: Optional[Win32Backend] = None,
        verify_exists_fn: Optional[Callable[[Path], bool]] = None,
    ) -> None:
        self.index = index or _DEFAULT_WINDOWS_INDEX
        self.backend = backend or NativeWin32Backend()
        self._exists = verify_exists_fn or (lambda p: p.is_file())

    def check_availability(self, query: str, *, preferred_editor: str = "Visual Studio Code") -> Dict[str, Any]:
        res = resolve_windows_app(query, index=self.index, preferred_editor=preferred_editor)
        if res.ambiguous_candidates:
            return {
                "installed": False,
                "ambiguous": True,
                "running": False,
                "app_name": query,
                "candidates": [c.name for c in res.ambiguous_candidates],
                "suggestions": res.suggestions,
            }
        if res.matched is None:
            return {
                "installed": False,
                "ambiguous": False,
                "running": False,
                "app_name": clean_windows_app_query(query) or query,
                "suggestions": res.suggestions,
            }
        wins = self.backend.list_windows()
        procs = self.backend.list_processes()
        mw, pids = _match_windows_for_entry(res.matched, wins, procs)
        return {
            "installed": True,
            "ambiguous": False,
            "running": bool(mw or pids),
            "app_name": res.matched.name,
            "app_type": res.matched.app_type,
            "executable_path": str(res.matched.executable_path) if res.matched.executable_path else "",
            "aumid": res.matched.aumid,
            "window_count": len(mw),
            "suggestions": [],
        }

    def list_running_apps(self) -> List[Dict[str, Any]]:
        wins = self.backend.list_windows()
        known = self.index.discover()
        proc_to_name: Dict[str, str] = {}
        for entry in known:
            for pn in entry.process_names:
                proc_to_name.setdefault(pn.lower(), entry.name)
            if entry.executable_path is not None:
                proc_to_name.setdefault(entry.executable_path.name.lower(), entry.name)
                proc_to_name.setdefault(entry.executable_path.stem.lower(), entry.name)

        seen: set[str] = set()
        out: List[Dict[str, Any]] = []
        for w in wins:
            pl = w.process_name.lower()
            if pl in _BACKGROUND_NOISE_PROCESSES:
                continue
            key = f"{pl}:{w.window_id}"
            if key in seen:
                continue
            seen.add(key)
            pstem = Path(pl).stem.lower() if pl else ""
            friendly = proc_to_name.get(pl) or proc_to_name.get(pstem) or w.app_name
            out.append(
                {
                    "app_name": friendly,
                    "title": w.title,
                    "process_name": w.process_name,
                    "pid": w.pid,
                    "window_id": w.window_id,
                    "minimized": w.minimized,
                    "maximized": w.maximized,
                    "focused": w.focused,
                }
            )
        return out

    def _resolve_active_browser(self, *, preferred_editor: str) -> Optional[WindowsAppEntry]:
        wins = self.backend.list_windows()
        procs = self.backend.list_processes()
        apps = self.index.discover()
        for bname in _BROWSER_PRIORITY_NAMES:
            r = resolve_windows_app(bname, index=self.index, preferred_editor=preferred_editor, allow_fuzzy=False, refresh_on_miss=False)
            if r.matched is not None:
                mw, pids = _match_windows_for_entry(r.matched, wins, procs)
                if mw or pids:
                    return r.matched
        for entry in apps:
            if entry.name in _BROWSER_PRIORITY_NAMES:
                return entry
        return None

    async def manage_app(
        self,
        *,
        action: str,
        app_name: Optional[str] = None,
        new_window: bool = False,
        preferred_editor: str = "Visual Studio Code",
    ) -> Dict[str, Any]:
        if action == "list":
            running = await asyncio.to_thread(self.list_running_apps)
            names = []
            for item in running:
                if item["app_name"] not in names:
                    names.append(item["app_name"])
            return {
                "success": True,
                "verified": True,
                "output": f"Running Windows applications ({len(names)}): {', '.join(names)}" if names else "No user-facing applications are currently open.",
                "data": {"apps": names, "windows": running},
            }

        if action == "list_installed":
            installed = await asyncio.to_thread(self.index.discover)
            names = sorted({e.name for e in installed}, key=str.lower)
            return {
                "success": True,
                "verified": True,
                "output": f"Installed Windows applications ({len(names)}): {', '.join(names[:80])}",
                "data": {"apps": names, "count": len(names)},
            }

        raw_q = (app_name or "").strip()
        if not raw_q:
            return {"success": False, "verified": False, "output": "app_name is required.", "error": "Missing app_name"}

        # Handle semantic browser reference ("bring back my browser" / "browser")
        low_q = raw_q.lower()
        entry: Optional[WindowsAppEntry] = None
        if low_q in ("browser", "my browser", "web browser"):
            entry = await asyncio.to_thread(self._resolve_active_browser, preferred_editor=preferred_editor)
            if entry is None:
                return {
                    "success": False,
                    "verified": True,
                    "output": "I couldn't find an installed or running web browser on this computer.",
                    "error": "No browser found",
                }
        else:
            res = await asyncio.to_thread(
                resolve_windows_app,
                raw_q,
                index=self.index,
                preferred_editor=preferred_editor,
            )
            if res.ambiguous_candidates:
                return {
                    "success": False,
                    "verified": True,
                    "output": res.reason,
                    "error": "Ambiguous application name",
                    "data": {
                        "ambiguous": True,
                        "candidates": [c.name for c in res.ambiguous_candidates],
                    },
                }
            if res.matched is None:
                sug = f" Closest matches: {', '.join(res.suggestions)}." if res.suggestions else ""
                return {
                    "success": False,
                    "verified": True,
                    "output": f"I couldn't find {raw_q} on this computer.{sug}",
                    "error": f"{raw_q} not installed",
                    "data": {"app_name": raw_q, "suggestions": res.suggestions},
                }
            entry = res.matched

        # Refresh once if cached win32 binary was moved or uninstalled since cache fill
        if entry.app_type in ("win32_exe", "shortcut") and entry.executable_path is not None:
            if not self._exists(entry.executable_path):
                self.index.invalidate()
                refreshed = await asyncio.to_thread(
                    resolve_windows_app,
                    raw_q,
                    index=self.index,
                    preferred_editor=preferred_editor,
                    refresh_on_miss=True,
                )
                if refreshed.matched is None or (
                    refreshed.matched.executable_path is not None and not self._exists(refreshed.matched.executable_path)
                ):
                    return {
                        "success": False,
                        "verified": True,
                        "output": f"I couldn't find {entry.name} on this computer (its installation path no longer exists).",
                        "error": f"Stale path for {entry.name}",
                        "data": {"app_name": entry.name, "cache_refreshed": True},
                    }
                entry = refreshed.matched

        if action == "check_available":
            avail = await asyncio.to_thread(self.check_availability, raw_q, preferred_editor=preferred_editor)
            st_txt = "installed and running" if avail.get("running") else "installed (not running)"
            return {
                "success": True,
                "verified": True,
                "output": f"{entry.name} is {st_txt}.",
                "data": avail,
            }

        ok_valid, valid_err = validate_windows_launch_target(entry)
        if not ok_valid:
            return {"success": False, "verified": False, "output": valid_err, "error": valid_err}

        wins = await asyncio.to_thread(self.backend.list_windows)
        procs = await asyncio.to_thread(self.backend.list_processes)
        matched_wins, matched_pids = _match_windows_for_entry(entry, wins, procs)

        if action == "open":
            if (matched_wins or matched_pids) and not new_window:
                for w in matched_wins:
                    await asyncio.to_thread(self.backend.show_window, w.window_id, "restore")
                    await asyncio.to_thread(self.backend.show_window, w.window_id, "focus")
                return {
                    "success": True,
                    "verified": True,
                    "output": f"{entry.name} is already open. I've brought it forward.",
                    "data": {
                        "app_name": entry.name,
                        "running": True,
                        "already_running": True,
                        "lifecycle_status": "already_running",
                        "window_count": len(matched_wins),
                    },
                }

            ok_launch, launch_detail = await self._dispatch_native_launch(entry)
            if not ok_launch:
                return {
                    "success": False,
                    "verified": False,
                    "output": f"Could not open {entry.name}: {launch_detail}",
                    "error": launch_detail,
                    "data": {"app_name": entry.name, "lifecycle_status": "launch_failed"},
                }

            started = False
            ready = False
            for wait_s in (0.15, 0.25, 0.35):
                await asyncio.sleep(wait_s)
                w2 = await asyncio.to_thread(self.backend.list_windows)
                p2 = await asyncio.to_thread(self.backend.list_processes)
                mw2, mp2 = _match_windows_for_entry(entry, w2, p2)
                if mw2:
                    started = True
                    ready = True
                    break
                if mp2:
                    started = True
            return {
                "success": True,
                "verified": ready or started,
                "output": f"{entry.name} is ready." if ready else (f"Opened {entry.name}." if started else f"Launch requested for {entry.name}, still starting."),
                "data": {
                    "app_name": entry.name,
                    "app_type": entry.app_type,
                    "running": started or ready,
                    "lifecycle_status": "ready" if ready else ("started" if started else "launch_requested"),
                },
            }

        if action in ("switch", "minimize", "maximize", "restore"):
            if not matched_wins:
                if action in ("switch", "restore") and entry.executable_path is None and not matched_pids:
                    return {
                        "success": False,
                        "verified": True,
                        "output": f"{entry.name} is not currently running.",
                        "error": f"{entry.name} is not running",
                    }
                if not matched_wins:
                    return {
                        "success": False,
                        "verified": True,
                        "output": f"No visible window found for {entry.name}.",
                        "error": f"No visible window for {entry.name}",
                    }
            cmd_map: Dict[str, Literal["restore", "minimize", "maximize", "focus"]] = {
                "switch": "focus",
                "minimize": "minimize",
                "maximize": "maximize",
                "restore": "restore",
            }
            target_w = matched_wins[0]
            ok_sw = await asyncio.to_thread(self.backend.show_window, target_w.window_id, cmd_map[action])
            if not ok_sw:
                return {"success": False, "verified": False, "output": f"Could not {action} {entry.name}."}
            past = {"switch": "Switched to", "minimize": "Minimized", "maximize": "Maximized", "restore": "Restored"}[action]
            return {
                "success": True,
                "verified": True,
                "output": f"{past} {entry.name}.",
                "data": {"app_name": entry.name, "window_id": target_w.window_id, "action": action, "running": True},
            }

        if action == "close":
            for pname in entry.process_names:
                if pname.lower() in PROTECTED_WINDOWS_PROCESSES:
                    return {
                        "success": False,
                        "verified": True,
                        "output": f"Refused to close protected Windows system process '{entry.name}'.",
                        "error": "Protected Windows system process.",
                    }
            if not matched_wins:
                return {
                    "success": False,
                    "verified": True,
                    "output": f"{entry.name} does not appear to have an open window to close.",
                    "error": f"{entry.name} not running",
                }
            sent = 0
            for w in matched_wins:
                if await asyncio.to_thread(self.backend.close_window_graceful, w.window_id):
                    sent += 1
            if sent == 0:
                return {"success": False, "verified": False, "output": f"Failed to send close request to {entry.name}."}
            await asyncio.sleep(0.2)
            remaining = _match_windows_for_entry(
                entry,
                await asyncio.to_thread(self.backend.list_windows),
                await asyncio.to_thread(self.backend.list_processes),
            )[0]
            if remaining:
                return {
                    "success": True,
                    "verified": True,
                    "output": f"Sent close request to {entry.name}; a save confirmation or prompt may require your input.",
                    "data": {"app_name": entry.name, "close_requested": True, "still_open": True},
                }
            return {
                "success": True,
                "verified": True,
                "output": f"Closed {entry.name}.",
                "data": {"app_name": entry.name, "close_requested": True, "running": False},
            }

        return {"success": False, "verified": False, "output": f"Unsupported action '{action}'."}

    async def _dispatch_native_launch(self, entry: WindowsAppEntry) -> Tuple[bool, str]:
        if entry.app_type == "uwp_store":
            return await asyncio.to_thread(self.backend.launch_aumid, entry.aumid)
        if entry.app_type == "uri_app":
            return await asyncio.to_thread(self.backend.launch_uri, entry.uri_target)
        assert entry.executable_path is not None
        ok, _pid, detail = await asyncio.to_thread(self.backend.launch_exe, entry.executable_path, entry.arguments)
        return ok, detail

    async def open_item(
        self,
        *,
        target: str,
        app_name: Optional[str] = None,
        reveal_in_folder: bool = False,
        authorized_roots: Optional[Sequence[Path]] = None,
        preferred_editor: str = "Visual Studio Code",
    ) -> Dict[str, Any]:
        import urllib.parse
        from jarvis.tools.security import BlockedActionError, default_authorized_roots, validate_path

        clean_target = (target or "").strip().strip("\"'")
        if _SHELL_INJECTION_RE.search(clean_target):
            raise BlockedActionError("Blocked unsafe characters in Windows open target.")

        parsed_url = urllib.parse.urlsplit(clean_target)
        if parsed_url.scheme and parsed_url.scheme.lower() not in ("", "http", "https") and not (
            len(clean_target) >= 2 and clean_target[1] == ":" and parsed_url.scheme.lower() == clean_target[0].lower()
        ):
            raise BlockedActionError(f"Blocked unsupported URL scheme '{parsed_url.scheme}:' in open_item.")
        if parsed_url.username or parsed_url.password:
            raise BlockedActionError("URLs containing embedded credentials are blocked in open_item.")

        if clean_target.startswith(("http://", "https://")):
            if app_name:
                app_res = await asyncio.to_thread(
                    resolve_windows_app, app_name, index=self.index, preferred_editor=preferred_editor
                )
                if app_res.matched is None:
                    return {
                        "success": False,
                        "verified": False,
                        "output": app_res.reason or f"Application '{app_name}' is not installed on this computer.",
                        "error": f"{app_name} unavailable",
                    }
                ok_v, err_v = validate_windows_launch_target(app_res.matched)
                if not ok_v:
                    return {"success": False, "verified": False, "output": err_v, "error": err_v}
                if app_res.matched.executable_path is not None:
                    ok, _pid, detail = await asyncio.to_thread(
                        self.backend.launch_exe, app_res.matched.executable_path, (clean_target,)
                    )
                    if not ok:
                        return {"success": False, "verified": False, "output": detail, "error": detail}
                    return {
                        "success": True,
                        "verified": True,
                        "output": f"Opened URL in {app_res.matched.name}: {clean_target}",
                        "data": {"url": clean_target, "app_name": app_res.matched.name, "running": True},
                    }
            # Fallback to registered default browser without invoking shell
            browser_entry = await asyncio.to_thread(self._resolve_active_browser, preferred_editor=preferred_editor)
            if browser_entry and browser_entry.executable_path is not None:
                ok, _pid, detail = await asyncio.to_thread(
                    self.backend.launch_exe, browser_entry.executable_path, (clean_target,)
                )
                if ok:
                    return {
                        "success": True,
                        "verified": True,
                        "output": f"Opened URL in {browser_entry.name}: {clean_target}",
                        "data": {"url": clean_target, "app_name": browser_entry.name, "running": True},
                    }
            return {
                "success": False,
                "verified": False,
                "output": "Could not locate an installed browser to open the URL.",
                "error": "No browser installed",
            }

        known_folder = resolve_windows_known_folder(clean_target)
        if known_folder is not None:
            resolved_path = validate_path(
                str(known_folder),
                authorized_roots=list(authorized_roots) if authorized_roots is not None else default_authorized_roots(),
                must_exist=True,
            )
        else:
            resolved_path = validate_path(
                clean_target,
                authorized_roots=list(authorized_roots) if authorized_roots is not None else default_authorized_roots(),
                must_exist=True,
            )

        # Prevent executing untrusted downloaded executables/scripts through document opening
        if resolved_path.is_file() and resolved_path.suffix.lower() in BLOCKED_DOCUMENT_EXTENSIONS and not reveal_in_folder:
            raise BlockedActionError(
                f"Blocked opening executable/script file '{resolved_path.name}' via document handler for security."
            )

        if reveal_in_folder:
            explorer_res = await asyncio.to_thread(resolve_windows_app, "File Explorer", index=self.index, refresh_on_miss=False)
            if explorer_res.matched and explorer_res.matched.executable_path is not None:
                ok, _pid, detail = await asyncio.to_thread(
                    self.backend.launch_exe,
                    explorer_res.matched.executable_path,
                    (f"/select,{resolved_path}",),
                )
            else:
                ok, detail = await asyncio.to_thread(self.backend.open_path, resolved_path.parent)
            if not ok:
                return {"success": False, "verified": False, "output": f"Could not reveal {resolved_path}: {detail}", "error": detail}
            return {
                "success": True,
                "verified": True,
                "output": f"Revealed {resolved_path.name} in File Explorer.",
                "data": {"path": str(resolved_path), "app_name": "File Explorer"},
            }

        if app_name:
            app_res = await asyncio.to_thread(resolve_windows_app, app_name, index=self.index, preferred_editor=preferred_editor)
            if app_res.matched is None:
                return {
                    "success": False,
                    "verified": False,
                    "output": app_res.reason or f"Application '{app_name}' is not installed on this computer.",
                    "error": f"{app_name} unavailable",
                }
            ok_v, err_v = validate_windows_launch_target(app_res.matched)
            if not ok_v:
                return {"success": False, "verified": False, "output": err_v, "error": err_v}
            if app_res.matched.executable_path is not None:
                ok, _pid, detail = await asyncio.to_thread(
                    self.backend.launch_exe,
                    app_res.matched.executable_path,
                    (str(resolved_path),),
                )
            else:
                ok, detail = await asyncio.to_thread(self.backend.open_path, resolved_path)
            if not ok:
                return {"success": False, "verified": False, "output": detail, "error": detail}
            return {
                "success": True,
                "verified": True,
                "output": f"Opened {resolved_path} in {app_res.matched.name}.",
                "data": {"path": str(resolved_path), "app_name": app_res.matched.name, "running": True},
            }

        ok, detail = await asyncio.to_thread(self.backend.open_path, resolved_path)
        if not ok:
            return {"success": False, "verified": False, "output": f"Could not open {resolved_path}: {detail}", "error": detail}
        return {
            "success": True,
            "verified": True,
            "output": f"Opened {resolved_path}.",
            "data": {"path": str(resolved_path)},
        }

    async def launch_multiple_apps(
        self,
        app_names: Sequence[str],
        *,
        max_concurrency: int = 3,
        preferred_editor: str = "Visual Studio Code",
    ) -> Dict[str, Any]:
        """Launch multiple independent applications concurrently within bounded concurrency limits."""
        sem = asyncio.Semaphore(max(1, min(4, int(max_concurrency))))

        async def _launch_one(name: str) -> Tuple[str, Dict[str, Any]]:
            async with sem:
                res = await self.manage_app(
                    action="open",
                    app_name=name,
                    preferred_editor=preferred_editor,
                )
                return name, res

        clean_names = [n.strip() for n in app_names if n and n.strip()]
        outcomes = await asyncio.gather(*[_launch_one(n) for n in clean_names])
        opened: List[str] = []
        failed: List[Tuple[str, str]] = []
        for req_name, res in outcomes:
            resolved_name = str((res.get("data") or {}).get("app_name") or req_name)
            if res.get("success"):
                opened.append(resolved_name)
            else:
                failed.append((req_name, str(res.get("output") or res.get("error") or "failed")))

        if opened and not failed:
            msg = (
                f"I've opened {', '.join(opened[:-1])} and {opened[-1]}."
                if len(opened) > 1
                else f"Opened {opened[0]}."
            )
        elif opened and failed:
            fail_names = ", ".join(f[0] for f in failed)
            open_str = (
                f"{', '.join(opened[:-1])} and {opened[-1]}" if len(opened) > 1 else opened[0]
            )
            msg = f"I've opened {open_str}, but {fail_names} doesn't appear to be installed or available."
        else:
            msg = "; ".join(f"{name}: {err}" for name, err in failed) or "No applications were launched."

        return {
            "success": bool(opened) and not failed,
            "partial_success": bool(opened) and bool(failed),
            "verified": all(bool(r.get("verified")) for _, r in outcomes),
            "output": msg,
            "data": {"opened": opened, "failed": [{"app": n, "reason": e} for n, e in failed]},
        }


_DEFAULT_WINDOWS_INDEX = WindowsAppIndex()
_DEFAULT_WINDOWS_CONTROLLER: Optional[WindowsApplicationController] = None


def get_windows_app_controller() -> WindowsApplicationController:
    global _DEFAULT_WINDOWS_CONTROLLER
    if _DEFAULT_WINDOWS_CONTROLLER is None:
        _DEFAULT_WINDOWS_CONTROLLER = WindowsApplicationController(index=_DEFAULT_WINDOWS_INDEX)
    return _DEFAULT_WINDOWS_CONTROLLER


def set_windows_app_controller(controller: Optional[WindowsApplicationController]) -> None:
    """Allow dependency injection of simulated Windows index/backend cleanly in tests."""
    global _DEFAULT_WINDOWS_CONTROLLER
    _DEFAULT_WINDOWS_CONTROLLER = controller
