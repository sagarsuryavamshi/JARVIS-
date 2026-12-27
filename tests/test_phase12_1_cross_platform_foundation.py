"""Phase 12.1 targeted tests — Cross-Platform Architecture Foundation."""

from __future__ import annotations

import builtins
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from jarvis.agent.agents import create_default_agent_registry
from jarvis.agent.router import HybridTaskRouter, select_best_agent_for_capability
from jarvis.core.preferences import sync_launch_at_login
from jarvis.daemon.launchagent import launchctl_status
from jarvis.platform import (
    CAPABILITY_IDS,
    CapabilityState,
    FuturePlatformAdapter,
    LinuxPlatformAdapter,
    MacOSPlatformAdapter,
    PlatformAdapterRegistry,
    PlatformCapabilityRegistry,
    WindowsPlatformAdapter,
    build_platform_info,
    clear_platform_detection_cache,
    detect_platform_info,
    normalize_architecture,
    normalize_os_family,
    resolve_app_paths,
    resolve_platform_target,
    resolve_user_directories,
)
from jarvis.tools import create_default_tool_registry
from jarvis.tools.registry import ConfirmationRequiredError, ToolResult


# ---------------------------------------------------------------------------
# 1–5. OS detection, CPU architecture normalization & unknown platform handling
# ---------------------------------------------------------------------------


def test_macos_platform_detection_and_caching() -> None:
    clear_platform_detection_cache()
    info = detect_platform_info()
    # On Apple Silicon Mac host, repeated calls return the identical cached object
    assert detect_platform_info() is info

    arm_mac = build_platform_info(
        os_name="Darwin",
        os_version="15.3",
        os_release="24.3.0",
        machine="arm64",
        environment="development",
    )
    assert arm_mac.os_family == "macos"
    assert arm_mac.architecture == "arm64"
    assert arm_mac.platform_target == "macos_apple_silicon"
    assert arm_mac.environment == "development"

    intel_mac = build_platform_info(
        os_name="Darwin",
        os_version="14.7",
        os_release="23.6.0",
        machine="x86_64",
        environment="packaged",
    )
    assert intel_mac.os_family == "macos"
    assert intel_mac.architecture == "x64"
    assert intel_mac.platform_target == "macos_intel"
    assert intel_mac.environment == "packaged"


def test_windows_platform_detection() -> None:
    win_x64 = build_platform_info(
        os_name="Windows",
        os_version="10.0.26100",
        os_release="11",
        machine="AMD64",
        environment="packaged",
    )
    assert win_x64.os_family == "windows"
    assert win_x64.architecture == "x64"
    assert win_x64.platform_target == "windows_x64"

    win_arm = build_platform_info(
        os_name="Windows",
        os_version="10.0.26100",
        os_release="11",
        machine="ARM64",
    )
    assert win_arm.os_family == "windows"
    assert win_arm.architecture == "arm64"
    assert win_arm.platform_target == "windows_arm64"


def test_linux_platform_detection_and_display_servers() -> None:
    linux_wayland = build_platform_info(
        os_name="Linux",
        os_version="#1 SMP",
        os_release="6.8.0",
        machine="x86_64",
        env={"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-0", "XDG_CURRENT_DESKTOP": "GNOME"},
    )
    assert linux_wayland.os_family == "linux"
    assert linux_wayland.architecture == "x64"
    assert linux_wayland.platform_target == "linux_x64"
    assert linux_wayland.display_server == "wayland"
    assert linux_wayland.desktop_environment == "GNOME"

    linux_x11 = build_platform_info(
        os_name="Linux",
        os_version="#1 SMP",
        os_release="6.8.0",
        machine="aarch64",
        env={"DISPLAY": ":0", "DESKTOP_SESSION": "xfce"},
    )
    assert linux_x11.architecture == "arm64"
    assert linux_x11.platform_target == "linux_arm64"
    assert linux_x11.display_server == "x11"
    assert linux_x11.desktop_environment == "xfce"

    linux_headless = build_platform_info(os_name="Linux", machine="x86_64", env={})
    assert linux_headless.display_server == "headless"


def test_architecture_normalization_and_unknown_platform() -> None:
    assert normalize_architecture("aarch64") == "arm64"
    assert normalize_architecture("arm64e") == "arm64"
    assert normalize_architecture("AMD64") == "x64"
    assert normalize_architecture("x86_64") == "x64"
    assert normalize_architecture("i686") == "x86"
    assert normalize_architecture("mips64") == "unknown"

    assert normalize_os_family("Darwin") == "macos"
    assert normalize_os_family("Windows") == "windows"
    assert normalize_os_family("Linux") == "linux"
    assert normalize_os_family("FreeBSD") == "unknown"
    assert resolve_platform_target("unknown", "x64") == "unknown"

    unk = build_platform_info(os_name="FreeBSD", machine="riscv64")
    assert unk.os_family == "unknown"
    assert unk.architecture == "unknown"
    assert unk.platform_target == "unknown"


# ---------------------------------------------------------------------------
# 6–8. Adapter selection, capability reporting, and unsupported operations
# ---------------------------------------------------------------------------


def test_platform_adapter_selection_and_caching() -> None:
    reg = PlatformAdapterRegistry()
    mac_info = build_platform_info(os_name="Darwin", machine="arm64")
    win_info = build_platform_info(os_name="Windows", machine="AMD64")
    lin_info = build_platform_info(os_name="Linux", machine="x86_64", env={"XDG_SESSION_TYPE": "wayland"})
    unk_info = build_platform_info(os_name="FreeBSD", machine="x86_64")

    mac_a = reg.get_adapter(mac_info)
    assert isinstance(mac_a, MacOSPlatformAdapter)
    assert reg.get_adapter(mac_info) is mac_a  # cached

    win_a = reg.get_adapter(win_info)
    assert isinstance(win_a, WindowsPlatformAdapter)
    assert win_a.supports_native_automation() is False

    lin_a = reg.get_adapter(lin_info)
    assert isinstance(lin_a, LinuxPlatformAdapter)
    assert lin_a.display_server == "wayland"
    assert lin_a.supports_native_automation() is False

    unk_a = reg.get_adapter(unk_info)
    assert isinstance(unk_a, FuturePlatformAdapter)
    assert unk_a.supports_native_automation() is False


@pytest.mark.asyncio
async def test_capability_reporting_and_honest_unsupported_results() -> None:
    reg = PlatformAdapterRegistry()
    win_info = build_platform_info(os_name="Windows", machine="AMD64")
    lin_info = build_platform_info(os_name="Linux", machine="x86_64", env={"DISPLAY": ":0"})
    mac_info = build_platform_info(os_name="Darwin", machine="arm64")

    mac_caps = reg.get_capability_registry(mac_info)
    assert mac_caps.get("app_launch").supported is True
    assert mac_caps.get("file_management").state == CapabilityState.AVAILABLE

    win_caps = reg.get_capability_registry(win_info)
    all_win = win_caps.list_all()
    assert set(all_win.keys()) == set(CAPABILITY_IDS)
    assert all_win["app_launch"].state == CapabilityState.UNSUPPORTED
    assert all_win["volume_control"].state == CapabilityState.UNSUPPORTED
    assert all_win["file_management"].state == CapabilityState.AVAILABLE
    assert win_caps.is_tool_supported("manage_application") is False
    assert win_caps.is_tool_supported("manage_file") is True

    matrix = PlatformCapabilityRegistry.capability_matrix()
    assert matrix["app_launch"]["macos"] == "supported"
    assert matrix["app_launch"]["windows"] == "requires_future_implementation"
    assert matrix["app_launch"]["linux"] == "requires_future_implementation"

    # Simulated Windows & Linux adapters never return simulated success
    for info in (win_info, lin_info):
        adapter = reg.get_adapter(info)
        results = [
            await adapter.launch_app("Spotify"),
            await adapter.close_app("Spotify"),
            await adapter.check_app_status("Spotify"),
            await adapter.open_file("notes.txt"),
            await adapter.open_folder("Documents"),
            await adapter.get_volume(),
            await adapter.set_volume(50),
            await adapter.get_brightness(),
            await adapter.set_brightness(70),
            await adapter.capture_screenshot(),
            await adapter.get_clipboard(authorized=True),
            await adapter.set_clipboard("hi", authorized=True),
            adapter.check_permission("microphone"),
        ]
        for res in results:
            assert res.success is False
            assert res.supported is False
            assert res.verified is False
            assert res.status == "unsupported"
            assert res.message


# ---------------------------------------------------------------------------
# 9. Prevention of macOS-only imports on simulated Windows and Linux startup
# ---------------------------------------------------------------------------


def test_windows_and_linux_startup_paths_avoid_macos_only_imports(monkeypatch) -> None:
    blocked = {"Quartz", "AppKit", "AVFoundation", "CoreBluetooth", "Vision", "Foundation"}
    orig_import = builtins.__import__

    def _guard_import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".", 1)[0]
        if top in blocked:
            raise AssertionError(f"Attempted macOS-only import '{name}' during simulated non-macOS execution!")
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guard_import)
    reg = PlatformAdapterRegistry()

    for os_name in ("Windows", "Linux"):
        info = build_platform_info(os_name=os_name, machine="x86_64")
        adapter = reg.get_adapter(info)
        cap_reg = reg.get_capability_registry(info)
        assert adapter.check_vision_permissions() == {
            "screen_recording": False,
            "camera": False,
            "accessibility": False,
        }
        assert adapter.get_displays() == []
        assert adapter.get_foreground_window() is None
        assert adapter.list_windows() == []
        assert adapter.is_shift_pressed() is False
        assert cap_reg.list_all()["app_launch"].state == CapabilityState.UNSUPPORTED

        with patch("platform.system", return_value=os_name):
            assert sync_launch_at_login(True)["supported"] is False
            st = launchctl_status()
            assert st["supported"] is False
            assert st["running"] is False


# ---------------------------------------------------------------------------
# 10 & 15. Cross-platform path resolution & existing macOS path preservation
# ---------------------------------------------------------------------------


def test_cross_platform_path_resolution_with_spaces_and_unicode(tmp_path: Path) -> None:
    win_info = build_platform_info(os_name="Windows", machine="AMD64")
    win_dirs = resolve_user_directories(
        platform_info=win_info,
        env={
            "USERPROFILE": r"C:\Users\Sagar Üser",
            "APPDATA": r"C:\Users\Sagar Üser\AppData\Roaming",
            "LOCALAPPDATA": r"C:\Users\Sagar Üser\AppData\Local",
            "TEMP": r"C:\Users\Sagar Üser\AppData\Local\Temp",
        },
    )
    assert str(win_dirs.documents_dir) == r"C:\Users\Sagar Üser\Documents"
    assert str(win_dirs.downloads_dir) == r"C:\Users\Sagar Üser\Downloads"
    assert str(win_dirs.app_data_dir) == r"C:\Users\Sagar Üser\AppData\Roaming\JARVIS"
    assert str(win_dirs.cache_dir) == r"C:\Users\Sagar Üser\AppData\Local\JARVIS\Cache"
    assert str(win_dirs.logs_dir) == r"C:\Users\Sagar Üser\AppData\Local\JARVIS\Logs"

    lin_info = build_platform_info(os_name="Linux", machine="x86_64")
    lin_dirs = resolve_user_directories(
        platform_info=lin_info,
        home=tmp_path / "home user",
        env={
            "XDG_DATA_HOME": str(tmp_path / "xdg data"),
            "XDG_CONFIG_HOME": str(tmp_path / "xdg config"),
            "XDG_CACHE_HOME": str(tmp_path / "xdg cache"),
            "XDG_STATE_HOME": str(tmp_path / "xdg state"),
        },
    )
    assert lin_dirs.app_data_dir == tmp_path / "xdg data" / "jarvis"
    assert lin_dirs.config_dir == tmp_path / "xdg config" / "jarvis"
    assert lin_dirs.cache_dir == tmp_path / "xdg cache" / "jarvis"
    assert lin_dirs.logs_dir == tmp_path / "xdg state" / "jarvis" / "logs"


def test_existing_macos_data_paths_preserved() -> None:
    mac_info = build_platform_info(os_name="Darwin", machine="arm64")
    home = Path.home()
    dirs = resolve_user_directories(platform_info=mac_info)
    assert dirs.app_data_dir == home / "Library" / "Application Support" / "JARVIS"
    assert dirs.logs_dir == home / "Library" / "Logs" / "JARVIS"
    assert dirs.cache_dir == home / "Library" / "Caches" / "JARVIS"

    app_paths = resolve_app_paths(bundled_mode=True, platform_info=mac_info)
    assert app_paths.data_dir == home / "Library" / "Application Support" / "JARVIS" / "data"
    assert app_paths.config_dir == home / "Library" / "Application Support" / "JARVIS" / "config"
    assert app_paths.logs_dir == home / "Library" / "Logs" / "JARVIS"
    assert app_paths.cache_dir == home / "Library" / "Caches" / "JARVIS"


# ---------------------------------------------------------------------------
# 11 & 12. macOS app-launch routing & direct-command fast path preservation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_macos_app_launch_routing_fast_path_and_simulated_windows_block(tmp_path: Path) -> None:
    from jarvis.config import Settings
    from jarvis.core.engine import JarvisEngine
    from jarvis.tools.macos import InstalledApp

    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
        agent_tasks_db_path=str(tmp_path / "tasks.db"),
    )
    engine = JarvisEngine(settings)
    engine.ollama = MagicMock()
    engine.ollama.chat = AsyncMock(side_effect=AssertionError("Direct app launch must not invoke LLM!"))

    fake_spotify = InstalledApp(
        name="Spotify",
        path=Path("/Applications/Spotify.app"),
        bundle_id="com.spotify.client",
    )

    # 1. Verify existing macOS direct fast-path works with 0 LLM calls
    with patch("jarvis.core.engine.resolve_macos_app", return_value=fake_spotify), patch(
        "jarvis.tools.macos.resolve_macos_app", return_value=fake_spotify
    ), patch("jarvis.tools.macos._is_app_running_native", return_value=True), patch(
        "jarvis.tools.macos._run_exec",
        new=AsyncMock(return_value=SimpleNamespace(returncode=0, stdout="", stderr="")),
    ):
        routed = await engine._maybe_handle_direct_system_action(
            "Open Spotify.",
            session_id="test_p12_1",
            identity=engine.active_personality,
        )
        assert routed is not None
        reply, tools_used, approval_id = routed
        assert "Spotify" in reply
        assert tools_used == ["manage_application"]
        assert approval_id is None
        engine.ollama.chat.assert_not_called()

    # 2. Verify HybridTaskRouter classifies "Open Spotify." as direct_tool
    router = HybridTaskRouter(agent_registry=engine.agent.agents, tool_registry=engine.tools)
    decision = router.route("Open Spotify.")
    assert decision.mode == "direct_tool"
    assert decision.needs_planning is False

    # 3. Simulate Windows active platform: direct app launch returns structured unsupported without resolve_macos_app
    from jarvis.platform.registry import get_platform_adapter_registry

    plat_reg = get_platform_adapter_registry()
    win_info = build_platform_info(os_name="Windows", machine="AMD64")
    plat_reg.set_override(platform_info=win_info)
    try:
        win_tools = create_default_tool_registry(authorized_roots=[tmp_path])
        win_tools._capability_registry = plat_reg.get_capability_registry(win_info)

        # ToolRegistry blocks execution cleanly when capability is unsupported on active platform
        t_res = await win_tools.execute("manage_application", {"action": "open", "app_name": "Spotify"})
        assert t_res.success is False
        assert t_res.data.get("unsupported_on_platform") is True

        # Router refuses to select manage_application when tool is unsupported on platform
        fake_agents = create_default_agent_registry(ollama=engine.ollama, tools=win_tools)
        assert (
            select_best_agent_for_capability(
                "app_launch",
                fake_agents,
                tool_registry=win_tools,
                required_tool="manage_application",
            )
            is None
        )

        # Engine fast path gives clear unsupported message instead of invoking macOS discovery
        with patch("jarvis.core.engine.resolve_macos_app", side_effect=AssertionError("Must not resolve macOS apps on Windows")):
            engine.tools = win_tools
            win_routed = await engine._maybe_handle_direct_system_action(
                "Open Spotify.",
                session_id="test_p12_1_win",
                identity=engine.active_personality,
            )
            assert win_routed is not None
            assert "Phase 12.2" in win_routed[0]
            assert win_routed[1] == []
    finally:
        plat_reg.clear_override()


# ---------------------------------------------------------------------------
# 13 & 14. Dependency isolation & authorization preservation
# ---------------------------------------------------------------------------


def test_platform_specific_dependency_markers_in_manifests() -> None:
    root = Path(__file__).resolve().parents[1]
    req_text = (root / "requirements.txt").read_text(encoding="utf-8")
    for line in req_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("pyobjc-"):
            assert 'sys_platform == "darwin"' in stripped, f"Missing darwin marker on: {stripped}"

    cargo_text = (root / "desktop" / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8")
    assert '[target.\'cfg(target_os = "macos")\'.dependencies]' in cargo_text
    assert "objc2-app-kit" in cargo_text


@pytest.mark.asyncio
async def test_authorization_preserved_through_platform_adapters(tmp_path: Path) -> None:
    adapter = MacOSPlatformAdapter(build_platform_info(os_name="Darwin", machine="arm64"))
    tools = create_default_tool_registry(authorized_roots=[tmp_path])

    # Confirmation-gated close_app without ToolRegistry is rejected
    no_reg_close = await adapter.close_app("TextEdit")
    assert no_reg_close.success is False
    assert no_reg_close.status == "permission_denied"

    # With ToolRegistry, confirmation requirement still fires cleanly
    with pytest.raises(ConfirmationRequiredError):
        await adapter.close_app("TextEdit", tool_registry=tools, session_id="auth_test")

    # Clipboard requires explicit authorization
    clip_read = await adapter.get_clipboard(authorized=False)
    assert clip_read.success is False
    assert clip_read.status == "permission_denied"

    clip_write = await adapter.set_clipboard("secret", authorized=False)
    assert clip_write.success is False
    assert clip_write.status == "permission_denied"

    # File path escaping authorized_roots fails validation
    outside = Path("/etc/passwd")
    with pytest.raises(PermissionError):
        await adapter.open_file(str(outside), authorized_roots=[tmp_path])
