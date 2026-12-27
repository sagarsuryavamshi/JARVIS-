"""Phase 12.9 — Cross-Platform Desktop and Linux Compatibility test suite."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from jarvis.platform import (
    get_platform_adapter,
    get_platform_adapter_registry,
)
from jarvis.platform.capabilities import OS_CAPABILITY_MATRIX, PlatformCapabilityRegistry
from jarvis.platform.detection import PlatformInfo, detect_platform_info
from jarvis.platform.linux_adapter import LinuxPlatformAdapter
from jarvis.platform.linux_control import (
    LinuxAppController,
    LinuxSystemController,
    parse_desktop_file,
)
from jarvis.platform.paths import resolve_user_directories
from jarvis.platform.windows_adapter import WindowsPlatformAdapter
from jarvis.tools.security import BlockedActionError, validate_path
from jarvis.tools.registry import ToolContext
from jarvis.tools.macos import (
    ManageAppArgs,
    OpenItemArgs,
    OpenSettingsArgs,
    PowerActionArgs,
    ScreenshotArgs,
    SystemAudioDisplayArgs,
    SystemConnectivityArgs,
    SystemInfoArgs,
    _handle_audio_display,
    _handle_manage_app,
    _handle_open_item,
    _handle_open_system_settings,
    _handle_screenshot,
    _handle_system_connectivity,
    _handle_system_info,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _linux_info(display_server: str = "wayland", desktop_env: str = "GNOME") -> PlatformInfo:
    return PlatformInfo(
        os_name="Linux",
        os_family="linux",
        os_version="6.8.0",
        os_release="6.8.0",
        architecture="x64",
        raw_architecture="x86_64",
        platform_target="linux_x64",
        environment="development",
        display_server=display_server,
        desktop_environment=desktop_env,
    )


def _windows_info() -> PlatformInfo:
    return PlatformInfo(
        os_name="Windows",
        os_family="windows",
        os_version="10.0.22631",
        os_release="10",
        architecture="x64",
        raw_architecture="AMD64",
        platform_target="windows_x64",
        environment="development",
    )


@pytest.fixture(autouse=True)
def _restore_platform_override():
    reg = get_platform_adapter_registry()
    reg.clear_override()
    yield
    reg.clear_override()


# --- 1 & 2. Windows / Linux initialization & conditional imports ---


def test_cross_platform_initialization_and_paths():
    win_info = _windows_info()
    lin_x11 = _linux_info(display_server="x11", desktop_env="KDE")
    lin_wl = _linux_info(display_server="wayland", desktop_env="GNOME")

    win_adapter = get_platform_adapter_registry().select_adapter_for_info(win_info)
    x11_adapter = get_platform_adapter_registry().select_adapter_for_info(lin_x11)
    wl_adapter = get_platform_adapter_registry().select_adapter_for_info(lin_wl)

    assert isinstance(win_adapter, WindowsPlatformAdapter)
    assert isinstance(x11_adapter, LinuxPlatformAdapter)
    assert isinstance(wl_adapter, LinuxPlatformAdapter)
    assert x11_adapter.display_server == "x11"
    assert wl_adapter.display_server == "wayland"
    assert wl_adapter.supports_native_automation() is True
    assert len(wl_adapter.get_session_limitations()) >= 2
    assert x11_adapter.get_session_limitations() == []

    # Linux & Windows OS paths resolve cleanly without macOS Library assumptions
    lin_paths = resolve_user_directories(
        platform_info=lin_wl,
        env={"HOME": "/home/alex", "XDG_DATA_HOME": "/home/alex/.local/share", "XDG_CONFIG_HOME": "/home/alex/.config"},
    )
    assert "/home/alex/.local/share/jarvis" in str(lin_paths.app_data_dir)
    assert "Library" not in str(lin_paths.app_data_dir)

    win_paths = resolve_user_directories(
        platform_info=win_info,
        env={"LOCALAPPDATA": r"C:\Users\Alex\AppData\Local", "APPDATA": r"C:\Users\Alex\AppData\Roaming"},
    )
    assert "JARVIS" in str(win_paths.app_data_dir)

    # Conditional Python dependencies isolate pyobjc & pycaw cleanly
    req_txt = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert 'sys_platform == "darwin"' in req_txt
    assert 'sys_platform == "win32"' in req_txt


# --- 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 21. Rust Tauri & React desktop structure verification ---


def test_desktop_rust_cross_platform_controls_and_lifecycle():
    lib_rs = (REPO_ROOT / "desktop" / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    bm_rs = (REPO_ROOT / "desktop" / "src-tauri" / "src" / "backend_manager.rs").read_text(encoding="utf-8")
    conf = json.loads((REPO_ROOT / "desktop" / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))

    # Native Windows/Linux decorations & shadow configured cleanly without touching macOS overlay traffic lights
    assert "get_desktop_platform_info" in lib_rs
    assert 'titlebar_style: if is_macos' in lib_rs
    assert "overlay_traffic_lights" in lib_rs
    assert "custom_native_controls" in lib_rs
    assert '#[cfg(not(target_os = "macos"))]' in lib_rs
    assert "mw.set_decorations(false)" in lib_rs

    # Tray uses icon_templated on macOS and standard default icon on Windows/Linux
    assert "builder.icon_templated(tmpl)" in lib_rs
    assert "app.default_window_icon()" in lib_rs
    assert "Alt+Shift+J" in lib_rs
    assert "Ctrl+," in lib_rs

    # Multi-monitor clamping, single instance, privacy settings, notifications, clean shutdown
    assert "pick_monitor_for_point" in lib_rs
    assert "clamp_floating_pos" in lib_rs
    assert "tauri_plugin_single_instance::init" in lib_rs
    assert "open_system_privacy_pane" in lib_rs
    assert "open_macos_privacy_pane" in lib_rs
    assert "notify-send" in lib_rs
    assert "ToastNotificationManager" in lib_rs
    assert "RunEvent::ExitRequested" in lib_rs
    assert "backend_for_exit.stop_blocking()" in lib_rs
    assert "terminate_child_gracefully" in bm_rs
    assert "SplitMix64" in bm_rs

    # Responsive window min sizes fit 1280x720 / 1366x768+ laptops comfortably
    w0 = conf["app"]["windows"][0]
    assert w0["minWidth"] <= 720 and w0["minHeight"] <= 560
    assert "icons/icon.ico" in conf["bundle"]["icon"]
    assert "icons/icon.png" in conf["bundle"]["icon"]


def test_desktop_react_themes_orb_shortcuts_and_wayland_fallback():
    topbar = (REPO_ROOT / "desktop" / "src" / "components" / "TopBar.tsx").read_text(encoding="utf-8")
    main_layout = (REPO_ROOT / "desktop" / "src" / "layouts" / "MainLayout.tsx").read_text(encoding="utf-8")
    floating_app = (REPO_ROOT / "desktop" / "src" / "floating" / "FloatingApp.tsx").read_text(encoding="utf-8")
    orb_js = (REPO_ROOT / "desktop" / "src" / "graphics" / "sky" / "orb.js").read_text(encoding="utf-8")
    css = (REPO_ROOT / "desktop" / "src" / "styles" / "global.css").read_text(encoding="utf-8")
    platform_ts = (REPO_ROOT / "desktop" / "src" / "utils" / "platform.ts").read_text(encoding="utf-8")

    # Right-side native-style controls on Windows/Linux; untouched macOS traffic lights
    assert "!isMac &&" in topbar
    assert "Minimize window" in topbar
    assert "Maximize or restore window" in topbar
    assert "Close window" in topbar

    # Cross-platform shortcuts in MainLayout
    assert 'e.key.toLowerCase() === "j"' in main_layout
    assert 'e.key.toLowerCase() === "o"' in main_layout
    assert 'e.key.toLowerCase() === "n"' in main_layout
    assert 'e.key === "Escape"' in main_layout

    # Floating orb compact fallback when compositor disables transparency (e.g. Wayland)
    assert "transparencySupported" in floating_app
    assert "transparent={transparencySupported}" in floating_app
    assert "bg-[#090c14]/95 rounded-2xl" in floating_app

    # WebGL2 fallback to Canvas 2D liquid orb preserved
    assert "webglcontextlost" in orb_js
    assert "Canvas 2D" in orb_js

    # Cross-platform typography + cream white & dark themes preserved cleanly
    for font in ("SF Pro Display", "Segoe UI", "Ubuntu", "Noto Sans"):
        assert font in css
    assert 'data-theme="warm_ivory"' in css

    # Adaptive graphics quality tiers stay distinct from AI model selection
    assert "computeAdaptiveGraphicsTier" in platform_ts
    assert '"lightweight"' in platform_ts


# --- 13. Cross-platform file path handling (Unicode, spaces, POSIX/Windows sandbox) ---


def test_cross_platform_unicode_paths(tmp_path: Path):
    space_dir = tmp_path / "My Folder हिंदी"
    space_dir.mkdir(parents=True)
    doc = space_dir / "रिपोर्ट notes (v1).txt"
    doc.write_text("cross platform data", encoding="utf-8")

    resolved = validate_path(str(doc), authorized_roots=[tmp_path], must_exist=True)
    assert resolved == doc.resolve()

    outside = tmp_path.parent / "outside_unauthorized.txt"
    with pytest.raises(BlockedActionError):
        validate_path(str(outside), authorized_roots=[tmp_path], must_exist=False)


# --- 14, 15, 16, 17. Linux XDG .desktop discovery, aliases, non-shell launch & xdg-open ---


def test_linux_desktop_app_discovery_resolution_and_launch(tmp_path: Path):
    apps_dir = tmp_path / "applications"
    apps_dir.mkdir()
    (apps_dir / "google-chrome.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Google Chrome\nGenericName=Web Browser\n"
        "Exec=/usr/bin/google-chrome-stable %U\nCategories=Network;WebBrowser;\n",
        encoding="utf-8",
    )
    (apps_dir / "code.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Visual Studio Code\n"
        "Exec=/usr/share/code/code --unity-launch %F\nCategories=Development;IDE;\n",
        encoding="utf-8",
    )
    (apps_dir / "spotify.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Spotify\nExec=spotify %U\n",
        encoding="utf-8",
    )
    (apps_dir / "hidden-helper.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Hidden Helper\nExec=/bin/true\nNoDisplay=true\n",
        encoding="utf-8",
    )

    spawned: list[list[str]] = []
    running_names: set[str] = set()

    def fake_spawn(argv):
        spawned.append(list(argv))
        return None

    def fake_proc_iter(_fields):
        return [SimpleNamespace(info={"name": n, "cmdline": [n]}) for n in running_names]

    ctrl = LinuxAppController(
        app_dirs_provider=lambda: [apps_dir],
        which_fn=lambda tool: f"/usr/bin/{tool}" if tool in ("gio", "xdg-open") else None,
        spawn_fn=fake_spawn,
        process_iter_fn=fake_proc_iter,
    )

    discovered = ctrl.discover_apps(refresh=True)
    names = [a.name for a in discovered]
    assert "Google Chrome" in names
    assert "Visual Studio Code" in names
    assert "Hidden Helper" not in names

    # Alias + Hinglish query resolution
    assert ctrl.resolve_app("chrome") is not None
    assert ctrl.resolve_app("vs code").desktop_id == "code.desktop"
    assert ctrl.resolve_app("Spotify kholo").name == "Spotify"

    # Non-shell launch via gio launch
    res_open = asyncio.run(ctrl.manage_app(action="open", app_name="vscode"))
    assert res_open["success"] is True
    assert spawned[-1] == ["gio", "launch", str(apps_dir / "code.desktop")]

    # Duplicate launch prevention when process is already running
    running_names.add("spotify")
    count_before = len(spawned)
    res_dup = asyncio.run(ctrl.manage_app(action="open", app_name="Spotify"))
    assert res_dup["success"] is True
    assert res_dup["data"]["already_running"] is True
    assert len(spawned) == count_before

    # xdg-open file inside authorized root & URL validation
    sample_doc = tmp_path / "readme.txt"
    sample_doc.write_text("hello linux", encoding="utf-8")
    res_file = asyncio.run(ctrl.open_item(target=str(sample_doc), authorized_roots=[tmp_path]))
    assert res_file["success"] is True
    assert spawned[-1] == ["/usr/bin/xdg-open", str(sample_doc.resolve())]

    with pytest.raises(BlockedActionError):
        asyncio.run(ctrl.open_item(target="javascript:alert(1)", authorized_roots=[tmp_path]))


def test_parse_desktop_file_skips_malformed(tmp_path: Path):
    bad = tmp_path / "bad.desktop"
    bad.write_text("not a desktop entry at all", encoding="utf-8")
    assert parse_desktop_file(bad) is None


# --- 18 & 19. Linux PipeWire/PulseAudio, brightness, nmcli Wi-Fi, BT, grim/scrot, X11 vs Wayland ---


def test_linux_system_controls_pipewire_pulse_wifi_bluetooth_brightness_screenshot(tmp_path: Path):
    bl_dir = tmp_path / "backlight" / "intel_backlight"
    bl_dir.mkdir(parents=True)
    (bl_dir / "brightness").write_text("250", encoding="utf-8")
    (bl_dir / "max_brightness").write_text("500", encoding="utf-8")

    commands_seen: list[list[str]] = []
    vol_state = {"pct": 0.45, "muted": False, "wifi": "enabled", "bt": True}

    def fake_run(argv, timeout=3.0):
        cmd = list(argv)
        commands_seen.append(cmd)
        if cmd[:2] == ["wpctl", "get-volume"]:
            suffix = " [MUTED]" if vol_state["muted"] else ""
            return subprocess.CompletedProcess(cmd, 0, f"Volume: {vol_state['pct']:.2f}{suffix}\n", "")
        if cmd[:2] == ["wpctl", "set-volume"]:
            vol_state["pct"] = int(cmd[3].rstrip("%")) / 100.0
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["wpctl", "set-mute"]:
            vol_state["muted"] = cmd[3] == "1"
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:3] == ["nmcli", "radio", "wifi"] and len(cmd) == 3:
            return subprocess.CompletedProcess(cmd, 0, f"{vol_state['wifi']}\n", "")
        if cmd[:4] == ["nmcli", "-t", "-f", "ACTIVE,SSID"]:
            return subprocess.CompletedProcess(cmd, 0, "yes:Office_5G\nno:Guest\n", "")
        if cmd[:3] == ["nmcli", "radio", "wifi"] and len(cmd) == 4:
            vol_state["wifi"] = "enabled" if cmd[3] == "on" else "disabled"
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[:2] == ["bluetoothctl", "show"]:
            return subprocess.CompletedProcess(cmd, 0, f"Controller AA:BB\n\tPowered: {'yes' if vol_state['bt'] else 'no'}\n", "")
        if cmd[:2] == ["bluetoothctl", "power"]:
            vol_state["bt"] = cmd[2] == "on"
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] in ("grim", "scrot"):
            Path(cmd[-1]).write_bytes(b"\x89PNG\r\n\x1a\n")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "unsupported")

    available_bins = {"wpctl", "nmcli", "bluetoothctl", "grim"}
    sys_ctrl = LinuxSystemController(
        which_fn=lambda tool: f"/usr/bin/{tool}" if tool in available_bins else None,
        run_fn=fake_run,
        backlight_root=tmp_path / "backlight",
    )

    # Volume get/set/mute
    res_gv = asyncio.run(sys_ctrl.handle_audio_display(action="get_volume"))
    assert res_gv["success"] is True and res_gv["data"]["volume"] == 45
    assert res_gv["data"]["backend"] == "pipewire"

    res_sv = asyncio.run(sys_ctrl.handle_audio_display(action="set_volume", level=70))
    assert res_sv["success"] is True and res_sv["data"]["volume"] == 70

    res_mute = asyncio.run(sys_ctrl.handle_audio_display(action="mute"))
    assert res_mute["success"] is True and res_mute["data"]["muted"] is True

    # Sysfs brightness read + write
    res_gb = asyncio.run(sys_ctrl.handle_audio_display(action="get_brightness"))
    assert res_gb["success"] is True and res_gb["data"]["brightness"] == 50
    res_sb = asyncio.run(sys_ctrl.handle_audio_display(action="set_brightness", level=80))
    assert res_sb["success"] is True and res_sb["data"]["brightness"] == 80

    # Wi-Fi + Bluetooth
    res_wifi = asyncio.run(sys_ctrl.handle_connectivity(feature="wifi", action="status"))
    assert res_wifi["success"] is True and res_wifi["data"]["ssid"] == "Office_5G"
    res_wifi_off = asyncio.run(sys_ctrl.handle_connectivity(feature="wifi", action="off"))
    assert res_wifi_off["success"] is True and res_wifi_off["data"]["wifi"] is False

    res_bt = asyncio.run(sys_ctrl.handle_connectivity(feature="bluetooth", action="status"))
    assert res_bt["success"] is True and res_bt["data"]["bluetooth"] is True

    # Wayland grim screenshot inside authorized root
    os.environ["XDG_SESSION_TYPE"] = "wayland"
    res_shot = asyncio.run(
        sys_ctrl.handle_screenshot(directory=str(tmp_path), filename="wayland_cap.png", authorized_roots=[tmp_path])
    )
    assert res_shot["success"] is True
    assert Path(res_shot["data"]["path"]).is_file()
    os.environ.pop("XDG_SESSION_TYPE", None)


def test_tool_handlers_dispatch_to_linux_and_matrix_updated(monkeypatch, tmp_path: Path):
    lin_info = _linux_info(display_server="x11", desktop_env="XFCE")
    lin_adapter = LinuxPlatformAdapter(platform_info=lin_info)
    get_platform_adapter_registry().set_override(adapter=lin_adapter, platform_info=lin_info)

    assert OS_CAPABILITY_MATRIX["app_launch"]["linux"] == "supported"
    assert OS_CAPABILITY_MATRIX["volume_control"]["linux"] == "supported"
    assert OS_CAPABILITY_MATRIX["desktop_notifications"]["linux"] == "supported"

    ctx = ToolContext(session_id="test_linux", personality_id="jarvis", authorized_roots=[tmp_path])
    fake_app_ctrl = MagicMock()
    fake_app_ctrl.manage_app = MagicMock(
        side_effect=lambda **kw: asyncio.sleep(0, result={"success": True, "verified": True, "output": f"Linux {kw['action']}", "data": {}})
    )
    fake_app_ctrl.open_item = MagicMock(
        side_effect=lambda **kw: asyncio.sleep(0, result={"success": True, "verified": True, "output": "Opened via xdg-open", "data": {}})
    )

    fake_sys_ctrl = MagicMock()
    fake_sys_ctrl.handle_audio_display = MagicMock(
        side_effect=lambda **kw: asyncio.sleep(0, result={"success": True, "verified": True, "output": "Volume 60%", "data": {"volume": 60}})
    )
    fake_sys_ctrl.handle_system_info = MagicMock(
        side_effect=lambda **kw: asyncio.sleep(0, result={"success": True, "verified": True, "output": "Linux system ok", "data": {"session_type": "x11"}})
    )
    fake_sys_ctrl.handle_connectivity = MagicMock(
        side_effect=lambda **kw: asyncio.sleep(0, result={"success": True, "verified": True, "output": "Wi-Fi on", "data": {"wifi": True}})
    )
    fake_sys_ctrl.handle_screenshot = MagicMock(
        side_effect=lambda **kw: asyncio.sleep(0, result={"success": True, "verified": True, "output": "Saved png", "data": {"path": str(tmp_path / "a.png")}})
    )
    fake_sys_ctrl.handle_open_settings = MagicMock(
        side_effect=lambda _page: asyncio.sleep(0, result={"success": True, "verified": True, "output": "Opened Xfce settings", "data": {}})
    )

    import jarvis.platform.linux_control as lc

    monkeypatch.setattr(lc, "get_linux_app_controller", lambda: fake_app_ctrl)
    monkeypatch.setattr(lc, "get_linux_system_controller", lambda: fake_sys_ctrl)

    r_app = asyncio.run(_handle_manage_app(ManageAppArgs(action="open", app_name="Firefox"), ctx))
    r_item = asyncio.run(_handle_open_item(OpenItemArgs(target="https://example.org"), ctx))
    r_vol = asyncio.run(_handle_audio_display(SystemAudioDisplayArgs(action="get_volume"), ctx))
    r_sys = asyncio.run(_handle_system_info(SystemInfoArgs(), ctx))
    r_wifi = asyncio.run(_handle_system_connectivity(SystemConnectivityArgs(feature="wifi", action="status"), ctx))
    r_shot = asyncio.run(_handle_screenshot(ScreenshotArgs(directory=str(tmp_path)), ctx))
    r_set = asyncio.run(_handle_open_system_settings(OpenSettingsArgs(page="wifi"), ctx))

    assert all(r.success for r in (r_app, r_item, r_vol, r_sys, r_wifi, r_shot, r_set))


# --- 20 & 21. Desktop capabilities route & macOS behavior preservation ---


def test_desktop_capabilities_route_and_macos_preservation():
    # Ensure host macOS detection & Apple Silicon capabilities remain intact
    host_info = detect_platform_info()
    if host_info.os_family == "macos":
        mac_adapter = get_platform_adapter()
        assert mac_adapter.os_family == "macos"
        assert mac_adapter.supports_capability("app_launch") is True
        cap_reg = PlatformCapabilityRegistry(adapter=mac_adapter, platform_info=host_info)
        assert cap_reg.get("volume_control").available is True

    # Ensure API route exists cleanly without broken imports
    from jarvis.api.routes import get_desktop_capabilities

    assert callable(get_desktop_capabilities)
