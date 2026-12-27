"""Phase 12.2 targeted tests — Windows Application Control and Fast Native Execution."""

from __future__ import annotations

import builtins
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Literal, Optional, Sequence, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from jarvis.agent.models import StepStatus
from jarvis.agent.orchestrator import AgentOrchestrator, AgentTaskStore
from jarvis.agent.planner import AgentPlanner, classify_task_request
from jarvis.agent.workflows import preflight_cross_app_plan
from jarvis.config import Settings
from jarvis.core.engine import JarvisEngine, extract_app_launch_request
from jarvis.platform import build_platform_info, get_platform_adapter_registry
from jarvis.platform.windows_apps import (
    WindowsAppEntry,
    WindowsAppIndex,
    WindowsApplicationController,
    WindowsWindowInfo,
    resolve_lnk_target_safely,
    resolve_windows_app,
    resolve_windows_known_folder,
    set_windows_app_controller,
    validate_windows_launch_target,
)
from jarvis.tools import create_default_tool_registry
from jarvis.tools.security import BlockedActionError, ConfirmationRequiredError


# ---------------------------------------------------------------------------
# Simulated Win32 backend & `.lnk` binary builder for deterministic testing
# ---------------------------------------------------------------------------


def _build_minimal_lnk(target_exe: str) -> bytes:
    """Build a valid minimal MS-SHLLINK v1 binary with LinkInfo.LocalBasePath (safe read-only fixture)."""
    header = bytearray(76)
    struct.pack_into("<I", header, 0, 76)  # HeaderSize
    header[4:20] = b"\x01\x14\x02\x00\x00\x00\x00\x00\xc0\x00\x00\x00\x00\x00\x00\x46"
    struct.pack_into("<I", header, 0x14, 0x02)  # LinkFlags = HasLinkInfo
    raw_path = target_exe.encode("latin-1") + b"\x00"
    local_base_off = 28
    link_info_size = local_base_off + len(raw_path)
    link_info = struct.pack("<IIIIIII", link_info_size, 28, 0x01, 0, local_base_off, 0, 0) + raw_path
    return bytes(header) + link_info


class FakeWin32Backend:
    """Simulated Win32 user32/shell32/psutil backend for Phase 12.2 tests."""

    def __init__(self) -> None:
        self.launched_exes: List[Tuple[str, Tuple[str, ...]]] = []
        self.launched_aumids: List[str] = []
        self.launched_uris: List[str] = []
        self.opened_paths: List[str] = []
        self.show_calls: List[Tuple[int, str]] = []
        self.close_calls: List[int] = []
        self.processes: List[Tuple[int, str]] = []
        self.windows: List[WindowsWindowInfo] = []
        self.keep_open_on_close_hwnds: set[int] = set()
        self.spawn_on_launch: bool = True
        self._next_pid = 4100
        self._next_hwnd = 9001

    def launch_exe(self, exe_path: Path, args: Sequence[str] = ()) -> Tuple[bool, Optional[int], str]:
        self.launched_exes.append((str(exe_path), tuple(args)))
        pid = self._next_pid
        self._next_pid += 1
        if self.spawn_on_launch:
            self.processes.append((pid, exe_path.name))
            hwnd = self._next_hwnd
            self._next_hwnd += 1
            self.windows.append(
                WindowsWindowInfo(
                    window_id=hwnd,
                    pid=pid,
                    process_name=exe_path.name,
                    app_name=exe_path.stem,
                    title=exe_path.stem,
                    focused=True,
                )
            )
        return True, pid, f"Launched {exe_path.name}"

    def launch_aumid(self, aumid: str) -> Tuple[bool, str]:
        self.launched_aumids.append(aumid)
        if self.spawn_on_launch:
            pid = self._next_pid
            self._next_pid += 1
            app_label = aumid.split(".")[1].split("_")[0] if "." in aumid else aumid
            self.processes.append((pid, "ApplicationFrameHost.exe"))
            hwnd = self._next_hwnd
            self._next_hwnd += 1
            self.windows.append(
                WindowsWindowInfo(
                    window_id=hwnd,
                    pid=pid,
                    process_name="ApplicationFrameHost.exe",
                    app_name=app_label,
                    title=app_label,
                    focused=True,
                )
            )
        return True, f"Activated {aumid}"

    def launch_uri(self, uri: str) -> Tuple[bool, str]:
        self.launched_uris.append(uri)
        return True, f"Opened {uri}"

    def open_path(self, target: Path, *, verb: str = "open", params: str = "") -> Tuple[bool, str]:
        self.opened_paths.append(str(target))
        return True, f"Opened {target}"

    def list_processes(self) -> List[Tuple[int, str]]:
        return list(self.processes)

    def list_windows(self) -> List[WindowsWindowInfo]:
        return list(self.windows)

    def show_window(self, hwnd: int, command: Literal["restore", "minimize", "maximize", "focus"]) -> bool:
        self.show_calls.append((hwnd, command))
        updated: List[WindowsWindowInfo] = []
        found = False
        for w in self.windows:
            if w.window_id == hwnd:
                found = True
                w = WindowsWindowInfo(
                    window_id=w.window_id,
                    pid=w.pid,
                    process_name=w.process_name,
                    app_name=w.app_name,
                    title=w.title,
                    visible=True,
                    minimized=(command == "minimize"),
                    maximized=(command == "maximize"),
                    focused=(command in ("focus", "restore", "maximize")),
                )
            updated.append(w)
        self.windows = updated
        return found

    def close_window_graceful(self, hwnd: int) -> bool:
        self.close_calls.append(hwnd)
        if hwnd in self.keep_open_on_close_hwnds:
            return True
        self.windows = [w for w in self.windows if w.window_id != hwnd]
        return True


def _sample_catalog(tmp_path: Path) -> Tuple[List[WindowsAppEntry], Dict[str, Path]]:
    bin_dir = tmp_path / "Program Files"
    bin_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    specs = [
        ("Google Chrome", "chrome.exe", ("chrome.exe",), 9, "start_menu", False),
        ("Microsoft Edge", "msedge.exe", ("msedge.exe",), 8, "app_paths_registry", False),
        ("Spotify", "Spotify.exe", ("spotify.exe",), 9, "start_menu", False),
        ("Visual Studio Code", "Code.exe", ("code.exe",), 9, "start_menu", False),
        ("Microsoft Word", "WINWORD.EXE", ("winword.exe",), 8, "app_paths_registry", False),
        ("File Explorer", "explorer.exe", ("explorer.exe",), 8, "windows_builtin", False),
        ("Notepad", "notepad.exe", ("notepad.exe",), 8, "windows_builtin", False),
        ("Windows Terminal", "wt.exe", ("windowsterminal.exe", "wt.exe"), 8, "windows_builtin", False),
        ("Command Prompt", "cmd.exe", ("cmd.exe",), 5, "windows_builtin", True),
    ]
    entries: List[WindowsAppEntry] = [
        WindowsAppEntry(
            name="Calculator",
            app_type="uwp_store",
            aumid="Microsoft.WindowsCalculator_8wekyb3d8bbwe!App",
            process_names=("calculatorapp.exe", "calculator.exe"),
            priority=9,
            source="uwp_apps",
        ),
        WindowsAppEntry(
            name="WhatsApp",
            app_type="uwp_store",
            aumid="5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App",
            process_names=("whatsapp.exe",),
            priority=8,
            source="uwp_apps",
        ),
    ]
    for name, exe_name, procs, prio, src, sensitive in specs:
        p = bin_dir / exe_name
        p.write_text("stub", encoding="utf-8")
        paths[name] = p
        entries.append(
            WindowsAppEntry(
                name=name,
                app_type="win32_exe",
                executable_path=p,
                process_names=procs,
                priority=prio,
                source=src,
                is_sensitive=sensitive,
            )
        )
    return entries, paths


@pytest.fixture
def sim_windows(tmp_path: Path):
    entries, paths = _sample_catalog(tmp_path)
    discover_calls = {"count": 0}

    def _discover() -> List[WindowsAppEntry]:
        discover_calls["count"] += 1
        return list(entries)

    index = WindowsAppIndex(discovery_provider=_discover, cache_ttl_seconds=60.0)
    backend = FakeWin32Backend()
    ctrl = WindowsApplicationController(index=index, backend=backend)

    plat_reg = get_platform_adapter_registry()
    win_info = build_platform_info(os_name="Windows", os_release="11", machine="AMD64")
    plat_reg.set_override(platform_info=win_info)
    set_windows_app_controller(ctrl)
    try:
        yield SimpleNamespace(
            ctrl=ctrl,
            index=index,
            backend=backend,
            entries=entries,
            paths=paths,
            discover_calls=discover_calls,
            win_info=win_info,
        )
    finally:
        set_windows_app_controller(None)
        plat_reg.clear_override()


# ---------------------------------------------------------------------------
# 1–4. Discovery, traditional & Store apps, aliases, `.lnk` parsing
# ---------------------------------------------------------------------------


def test_windows_app_discovery_and_lnk_resolution(tmp_path: Path, sim_windows) -> None:
    lnk_file = tmp_path / "Spotify.lnk"
    target = r"C:\Users\TestUser\AppData\Roaming\Spotify\Spotify.exe"
    lnk_file.write_bytes(_build_minimal_lnk(target))
    assert resolve_lnk_target_safely(lnk_file) == Path(target)

    # Catalog discovery works and deduplicates by identity
    discovered = sim_windows.index.discover()
    names = {e.name for e in discovered}
    assert {"Google Chrome", "Spotify", "Visual Studio Code", "Calculator", "File Explorer"} <= names
    assert sim_windows.discover_calls["count"] == 1

    # Cached lookup reuses discovered index without repeating discovery scan
    r_chrome = resolve_windows_app("Chrome", index=sim_windows.index)
    r_code = resolve_windows_app("VS Code", index=sim_windows.index)
    r_editor = resolve_windows_app("code editor", index=sim_windows.index, preferred_editor="Visual Studio Code")
    r_word = resolve_windows_app("Word", index=sim_windows.index)
    r_explorer = resolve_windows_app("Explorer", index=sim_windows.index)
    r_calc = resolve_windows_app("Calculator", index=sim_windows.index)

    assert r_chrome.matched is not None and r_chrome.matched.name == "Google Chrome"
    assert r_code.matched is not None and r_code.matched.name == "Visual Studio Code"
    assert r_editor.matched is not None and r_editor.matched.name == "Visual Studio Code"
    assert r_word.matched is not None and r_word.matched.name == "Microsoft Word"
    assert r_explorer.matched is not None and r_explorer.matched.name == "File Explorer"
    assert r_calc.matched is not None and r_calc.matched.app_type == "uwp_store"
    assert sim_windows.discover_calls["count"] == 1  # Zero duplicate scans


# ---------------------------------------------------------------------------
# 5–6. Hinglish recognition & ambiguity handling
# ---------------------------------------------------------------------------


def test_english_hinglish_patterns_and_ambiguity_detection(tmp_path: Path) -> None:
    assert extract_app_launch_request("Open Spotify.") == ("Spotify", False, "open")
    assert extract_app_launch_request("Spotify kholo") == ("Spotify", True, "open")
    assert extract_app_launch_request("Chrome open karo") == ("Chrome", True, "open")
    assert extract_app_launch_request("Calculator chalao") == ("Calculator", True, "open")
    assert extract_app_launch_request("Calculator band karo") == ("Calculator", True, "close")
    assert extract_app_launch_request("Switch to Chrome.") == ("Chrome", False, "switch")
    assert extract_app_launch_request("Minimize Spotify.") == ("Spotify", False, "minimize")
    assert extract_app_launch_request("Maximize VS Code.") == ("VS Code", False, "maximize")
    assert extract_app_launch_request("Bring back my browser.") == ("browser", False, "switch")
    assert extract_app_launch_request("Which applications are running?") == ("running", True, "list")

    # Ambiguity: two Visual Studio editions installed
    vs1 = WindowsAppEntry(name="Visual Studio 2022", app_type="win32_exe", executable_path=tmp_path / "devenv.exe", priority=8)
    vs2 = WindowsAppEntry(name="Visual Studio Code", app_type="win32_exe", executable_path=tmp_path / "Code.exe", priority=8)
    amb_index = WindowsAppIndex(discovery_provider=lambda: [vs1, vs2])
    amb = resolve_windows_app("Visual Studio", index=amb_index)
    assert amb.matched is None
    assert len(amb.ambiguous_candidates) == 2
    assert "Which one would you like to open?" in amb.reason

    # Sensitive/admin utility rejects sloppy fuzzy matches
    cmd_only = WindowsAppEntry(
        name="Command Prompt",
        app_type="system_app",
        executable_path=tmp_path / "cmd.exe",
        is_sensitive=True,
    )
    sens_idx = WindowsAppIndex(discovery_provider=lambda: [cmd_only])
    sloppy = resolve_windows_app("cmddx", index=sens_idx)
    assert sloppy.matched is None


# ---------------------------------------------------------------------------
# 7–12. Launch dispatch, stale cache refresh, already-running, close & windows
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_launch_store_and_desktop_cache_refresh_and_already_running(sim_windows) -> None:
    tools = create_default_tool_registry()

    # 1. Microsoft Store UWP launch (Calculator)
    calc_res = await tools.execute("manage_application", {"action": "open", "app_name": "Calculator"})
    assert calc_res.success is True
    assert calc_res.verified is True
    assert "Calculator" in calc_res.output
    assert sim_windows.backend.launched_aumids == ["Microsoft.WindowsCalculator_8wekyb3d8bbwe!App"]
    assert sim_windows.backend.launched_exes == []

    # 2. Desktop Win32 launch (Google Chrome)
    chrome_res = await tools.execute("manage_application", {"action": "open", "app_name": "Chrome"})
    assert chrome_res.success is True
    assert chrome_res.verified is True
    assert len(sim_windows.backend.launched_exes) == 1

    # 3. Already running: activates existing window without launching duplicate instance
    chrome_again = await tools.execute("manage_application", {"action": "open", "app_name": "Chrome"})
    assert chrome_again.success is True
    assert chrome_again.data.get("already_running") is True
    assert "already open" in chrome_again.output.lower()
    assert len(sim_windows.backend.launched_exes) == 1  # No duplicate spawn

    # 4. Window lifecycle: minimize, maximize, restore, switch ("bring back my browser"), list
    min_res = await tools.execute("manage_application", {"action": "minimize", "app_name": "Chrome"})
    assert min_res.success is True
    assert min_res.output == "Minimized Google Chrome."

    max_res = await tools.execute("manage_application", {"action": "maximize", "app_name": "Chrome"})
    assert max_res.success is True

    sw_res = await tools.execute("manage_application", {"action": "switch", "app_name": "my browser"})
    assert sw_res.success is True
    assert "Google Chrome" in sw_res.output

    list_res = await tools.execute("manage_application", {"action": "list"})
    assert list_res.success is True
    assert "Google Chrome" in list_res.data["apps"]

    # 5. Stale cache invalidation: delete Notepad.exe from temp dir after discovery, verify cache refreshes once cleanly
    sim_windows.paths["Notepad"].unlink()
    calls_before = sim_windows.discover_calls["count"]
    stale_res = await tools.execute("manage_application", {"action": "open", "app_name": "Notepad"})
    assert stale_res.success is False
    assert stale_res.data.get("cache_refreshed") is True
    assert sim_windows.discover_calls["count"] == calls_before + 1


@pytest.mark.asyncio
async def test_graceful_closing_approval_gate_and_protected_processes(sim_windows) -> None:
    tools = create_default_tool_registry()
    # Start Calculator & Notepad
    await tools.execute("manage_application", {"action": "open", "app_name": "Calculator"})
    await tools.execute("manage_application", {"action": "open", "app_name": "Notepad"})

    # Close MUST enforce ConfirmationRequiredError through ApprovalManager
    with pytest.raises(ConfirmationRequiredError) as exc_info:
        await tools.execute("manage_application", {"action": "close", "app_name": "Calculator"}, session_id="s_close")

    aid = exc_info.value.approval.approval_id
    tools.approvals.approve(aid)
    closed = await tools.execute(
        "manage_application",
        {"action": "close", "app_name": "Calculator"},
        session_id="s_close",
        approval_id=aid,
    )
    assert closed.success is True
    assert "Closed Calculator" in closed.output
    assert len(sim_windows.backend.close_calls) == 1

    # Unsaved prompt simulation: window stays open after WM_CLOSE -> honest prompt message
    notepad_win = [w for w in sim_windows.backend.windows if w.process_name.lower() == "notepad.exe"][0]
    sim_windows.backend.keep_open_on_close_hwnds.add(notepad_win.window_id)
    with pytest.raises(ConfirmationRequiredError) as exc2:
        await tools.execute("manage_application", {"action": "close", "app_name": "Notepad"}, session_id="s_close2")
    aid2 = exc2.value.approval.approval_id
    tools.approvals.approve(aid2)
    keep_res = await tools.execute(
        "manage_application",
        {"action": "close", "app_name": "Notepad"},
        session_id="s_close2",
        approval_id=aid2,
    )
    assert keep_res.success is True
    assert keep_res.data.get("still_open") is True
    assert "save confirmation" in keep_res.output.lower()


# ---------------------------------------------------------------------------
# 13. Multiple application launching & partial completion
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_app_launching_and_partial_completion(sim_windows, tmp_path: Path) -> None:
    tools = create_default_tool_registry(authorized_roots=[tmp_path])

    # Direct bounded concurrent controller launch with 1 missing app
    batch = await sim_windows.ctrl.launch_multiple_apps(["Chrome", "Spotify", "Android Studio"])
    assert batch["partial_success"] is True
    assert set(batch["data"]["opened"]) == {"Google Chrome", "Spotify"}
    assert batch["data"]["failed"][0]["app"] == "Android Studio"
    assert "Android Studio" in batch["output"]

    # Phase 11 planner builds deterministic 0-LLM plan for multi-app launch
    fake_ollama = MagicMock()
    fake_ollama.chat = AsyncMock(side_effect=AssertionError("Must not invoke LLM for multi-app open plan"))
    planner = AgentPlanner(ollama=fake_ollama, tools=tools)
    plan = await planner.create_plan("Launch VS Code, Terminal and File Explorer.")
    assert len(plan.steps) == 3
    assert [s.arguments["app_name"] for s in plan.steps] == ["VS Code", "Terminal", "File Explorer"]
    assert classify_task_request("Open Chrome and Spotify.").needs_planning is True

    # Preflight allows partial multi-app plans to run installed apps and fail only the missing app step
    partial_plan = await planner.create_plan("Open Chrome, Spotify and Android Studio.")
    preflight_err = preflight_cross_app_plan(
        partial_plan,
        original_request="Open Chrome, Spotify and Android Studio.",
        availability_checker=sim_windows.ctrl.check_availability,
    )
    assert preflight_err is None

    orch = AgentOrchestrator(
        ollama=fake_ollama,
        tools=tools,
        store=AgentTaskStore(tmp_path / "agent_tasks.db"),
        app_availability_checker=sim_windows.ctrl.check_availability,
    )
    task = await orch.create_and_run_task("Open Chrome, Spotify and Android Studio.", prebuilt_plan=partial_plan)
    assert task.plan is not None
    assert any(s.status == StepStatus.COMPLETED for s in task.plan.steps)
    assert any(s.status == StepStatus.FAILED for s in task.plan.steps)


# ---------------------------------------------------------------------------
# 14–16. File/folder opening, Unicode/spaces, injection & auth rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_windows_file_folder_opening_security_and_injection(sim_windows, tmp_path: Path) -> None:
    # Known folder & OneDrive redirection support
    redirected = resolve_windows_known_folder(
        "Documents",
        shell_folders={"Personal": r"C:\Users\Sagar Üser\OneDrive\Documents"},
    )
    assert str(redirected) == r"C:\Users\Sagar Üser\OneDrive\Documents"

    docs_dir = tmp_path / "My Documents Ü"
    docs_dir.mkdir(parents=True)
    report_file = docs_dir / "Quarterly Report 2026.pdf"
    report_file.write_text("%PDF-1.4\n", encoding="utf-8")
    bad_script = docs_dir / "installer.ps1"
    bad_script.write_text("Write-Host bad", encoding="utf-8")

    tools = create_default_tool_registry(authorized_roots=[tmp_path])

    # Open PDF in default registered app
    res_doc = await tools.execute("open_item", {"target": str(report_file)})
    assert res_doc.success is True
    assert str(report_file) in sim_windows.backend.opened_paths

    # Reveal file in File Explorer (/select,<path> passed as safe argv)
    res_rev = await tools.execute("open_item", {"target": str(report_file), "reveal_in_folder": True})
    assert res_rev.success is True
    assert sim_windows.backend.launched_exes[-1][1] == (f"/select,{report_file}",)

    # Open project folder in VS Code
    res_vsc = await tools.execute("open_item", {"target": str(docs_dir), "app_name": "VS Code"})
    assert res_vsc.success is True
    assert "Visual Studio Code" in res_vsc.output

    # Block executing dangerous scripts/installers via open_item
    with pytest.raises(BlockedActionError):
        await tools.execute("open_item", {"target": str(bad_script)})

    # Block unauthorized paths outside authorized_roots
    with pytest.raises(PermissionError):
        await tools.execute("open_item", {"target": str(tmp_path.parent / "secret.txt")})

    # Command injection prevention on targets & entries
    with pytest.raises(BlockedActionError):
        await tools.execute("open_item", {"target": f"{report_file} && calc.exe"})

    injected_entry = WindowsAppEntry(
        name="Spotify; calc.exe",
        app_type="win32_exe",
        executable_path=sim_windows.paths["Spotify"],
    )
    ok_val, _ = validate_windows_launch_target(injected_entry)
    assert ok_val is False


# ---------------------------------------------------------------------------
# 17–18. Simple command LLM bypass on Windows + macOS platform isolation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_simple_command_llm_bypass_on_simulated_windows(sim_windows, tmp_path: Path) -> None:
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
        agent_tasks_db_path=str(tmp_path / "tasks.db"),
    )
    engine = JarvisEngine(settings)
    engine.ollama = MagicMock()
    engine.ollama.chat = AsyncMock(side_effect=AssertionError("Simple Windows app launch must not invoke Ollama!"))
    engine.tools = create_default_tool_registry(authorized_roots=[tmp_path])

    for cmd in ("Open Spotify.", "Chrome open karo"):
        routed = await engine._maybe_handle_direct_system_action(
            cmd,
            session_id="p12_2_fast",
            identity=engine.active_personality,
        )
        assert routed is not None
        reply, tools_used, approval_id = routed
        assert tools_used == ["manage_application"]
        assert approval_id is None
        assert ("Spotify" in reply) or ("Chrome" in reply)

    engine.ollama.chat.assert_not_called()


def test_macos_isolation_never_imports_windows_libraries(monkeypatch) -> None:
    blocked_win = {"winreg", "win32com", "win32api", "win32gui", "msvcrt"}
    orig_import = builtins.__import__

    def _guard_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in blocked_win:
            raise AssertionError(f"Attempted Windows-only import '{name}' during macOS isolation test!")
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guard_import)
    with patch("sys.platform", "darwin"):
        idx = WindowsAppIndex()
        assert idx.discover() == []

    # Active macOS adapter & alias table remain intact
    from jarvis.platform import get_platform_adapter
    from jarvis.tools.macos import _APP_ALIAS_MAP

    assert get_platform_adapter().os_family == "macos"
    assert "spotify" in _APP_ALIAS_MAP
    assert "vscode" in _APP_ALIAS_MAP
