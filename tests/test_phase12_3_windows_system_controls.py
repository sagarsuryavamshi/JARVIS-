"""Phase 12.3 targeted tests — Windows System Controls."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from jarvis.agent.planner import classify_task_request
from jarvis.config import Settings
from jarvis.core.engine import (
    JarvisEngine,
    extract_audio_display_request,
    extract_power_action_request,
    extract_screenshot_request,
    extract_settings_page_request,
    extract_system_connectivity_request,
    extract_system_info_request,
)
from jarvis.platform import build_platform_info, get_platform_adapter, get_platform_adapter_registry
from jarvis.platform.windows_system import (
    WindowsAudioState,
    WindowsBatteryInfo,
    WindowsBluetoothState,
    WindowsBrightnessState,
    WindowsMonitorInfo,
    WindowsPowerResult,
    WindowsSystemController,
    WindowsWifiState,
    set_windows_system_controller,
)
from jarvis.tools import create_default_tool_registry
from jarvis.tools.security import ConfirmationRequiredError


# ---------------------------------------------------------------------------
# Simulated Windows system control backend (safe in-memory mock, zero OS changes)
# ---------------------------------------------------------------------------


class FakeWindowsSystemBackend:
    def __init__(self) -> None:
        self.audio_available = True
        self.volume = 40
        self.muted = False
        self.device_name = "Speakers (Realtek Audio)"
        self.mismatch_mute = False

        self.monitors: List[WindowsMonitorInfo] = [
            WindowsMonitorInfo(
                instance_name=r"DISPLAY\LEN4037\1",
                label="Internal Display (1)",
                current_brightness=65,
                supported=True,
                is_internal=True,
            )
        ]

        self.wifi_state = WindowsWifiState(
            status="connected",
            enabled=True,
            connected=True,
            ssid="Office_WiFi",
            internet_available=True,
            adapter_name="Wi-Fi",
        )
        self.wifi_deny_toggle = False
        self.wifi_mismatch = False

        self.bt_state = WindowsBluetoothState(
            available=True,
            enabled=True,
            connected_devices=({"name": "Keychron K3", "type": "keyboard"}, {"name": "Sony WH-1000XM5", "type": "audio"}),
        )
        self.bt_deny_toggle = False

        self.battery_info = WindowsBatteryInfo(
            has_battery=True,
            percent=78,
            charging=False,
            ac_connected=False,
            battery_saver=False,
            remaining_seconds=9000,
            status_text="78% (on battery)",
        )

        self.screenshot_create_file = True
        self.power_calls: List[str] = []
        self.power_reject = False
        self.opened_uris: List[str] = []

    def get_audio_state(self) -> WindowsAudioState:
        if not self.audio_available:
            return WindowsAudioState(available=False, error="No default audio output device detected.")
        return WindowsAudioState(available=True, volume=self.volume, muted=self.muted, device_name=self.device_name)

    def set_volume(self, level: int, *, preserve_mute: bool = True) -> WindowsAudioState:
        if not self.audio_available:
            return WindowsAudioState(available=False, error="No default audio output device detected.")
        self.volume = max(0, min(100, int(level)))
        if not preserve_mute:
            self.muted = False
        return WindowsAudioState(available=True, volume=self.volume, muted=self.muted, device_name=self.device_name)

    def set_mute(self, muted: bool) -> WindowsAudioState:
        if not self.audio_available:
            return WindowsAudioState(available=False, error="No audio endpoint.")
        if not self.mismatch_mute:
            self.muted = muted
        return WindowsAudioState(available=True, volume=self.volume, muted=self.muted, device_name=self.device_name)

    def list_monitors_brightness(self) -> List[WindowsMonitorInfo]:
        return list(self.monitors)

    def set_brightness(self, level: int, *, instance_name: Optional[str] = None) -> WindowsBrightnessState:
        clamped = max(0, min(100, int(level)))
        updated: List[WindowsMonitorInfo] = []
        applied = False
        for m in self.monitors:
            if m.supported and (instance_name is None or m.instance_name == instance_name):
                updated.append(WindowsMonitorInfo(m.instance_name, m.label, clamped, True, m.is_internal))
                applied = True
            else:
                updated.append(m)
        if not applied:
            return WindowsBrightnessState(supported=False, error="Monitor does not support WMI brightness.")
        self.monitors = updated
        return WindowsBrightnessState(supported=True, brightness=clamped, monitors=tuple(updated))

    def get_wifi_state(self) -> WindowsWifiState:
        return self.wifi_state

    def set_wifi_enabled(self, enabled: bool) -> WindowsWifiState:
        if self.wifi_deny_toggle:
            return WindowsWifiState(status="permission_denied", enabled=None, connected=False, error="Access denied by Windows policy.")
        if self.wifi_mismatch:
            return self.wifi_state
        self.wifi_state = WindowsWifiState(
            status="enabled" if enabled else "disabled",
            enabled=enabled,
            connected=False if not enabled else self.wifi_state.connected,
            ssid=self.wifi_state.ssid if enabled else None,
            adapter_name="Wi-Fi",
        )
        return self.wifi_state

    def get_bluetooth_state(self) -> WindowsBluetoothState:
        return self.bt_state

    def set_bluetooth_enabled(self, enabled: bool) -> WindowsBluetoothState:
        if self.bt_deny_toggle:
            return WindowsBluetoothState(available=True, enabled=None, permission_denied=True, error="Permission denied.")
        self.bt_state = WindowsBluetoothState(
            available=True,
            enabled=enabled,
            connected_devices=self.bt_state.connected_devices if enabled else (),
        )
        return self.bt_state

    def get_battery_status(self) -> WindowsBatteryInfo:
        return self.battery_info

    def get_system_snapshot(self) -> Dict[str, Any]:
        return {
            "os": "Windows 11",
            "os_version": "10.0.26100",
            "processor": "AMD Ryzen 7",
            "cpu_percent": 18.5,
            "memory_total_gb": 16.0,
            "memory_available_gb": 9.4,
            "memory_used_gb": 6.6,
            "memory_percent": 41.2,
            "disk_free_gb": 240.5,
            "disk_total_gb": 512.0,
            "uptime_seconds": 7500,
        }

    def capture_screenshot(
        self,
        dest: Path,
        *,
        mode: Literal["primary", "display", "active_window", "full_desktop"] = "primary",
        display_index: int = 0,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        if not self.screenshot_create_file:
            return False, "Protected DRM content prevented screen capture.", {}
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
        return True, f"Screenshot saved to {dest}.", {"path": str(dest), "mode": mode, "size_bytes": dest.stat().st_size}

    def execute_power_action(
        self, action: Literal["lock_screen", "sleep", "sleep_display", "shutdown", "restart", "sign_out"]
    ) -> WindowsPowerResult:
        self.power_calls.append(action)
        if self.power_reject:
            return WindowsPowerResult(success=False, verified=False, message=f"Windows rejected {action}.", error="OS rejected", requires_elevation=True)
        return WindowsPowerResult(success=True, verified=True, message=f"Executed {action}.")

    def open_settings_uri(self, uri: str) -> Tuple[bool, str]:
        self.opened_uris.append(uri)
        return True, f"Opened {uri}"


@pytest.fixture
def sim_win_sys():
    backend = FakeWindowsSystemBackend()
    ctrl = WindowsSystemController(backend=backend, default_step=10)
    plat_reg = get_platform_adapter_registry()
    win_info = build_platform_info(os_name="Windows", os_release="11", machine="AMD64")
    plat_reg.set_override(platform_info=win_info)
    set_windows_system_controller(ctrl)
    try:
        yield backend, ctrl
    finally:
        set_windows_system_controller(None)
        plat_reg.clear_override()


# ---------------------------------------------------------------------------
# 1–4. Volume, Mute preservation & Brightness multi-monitor/unsupported checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_windows_volume_mute_and_percentage_validation(sim_win_sys) -> None:
    backend, _ctrl = sim_win_sys
    tools = create_default_tool_registry()

    r_get = await tools.execute("system_audio_display", {"action": "get_volume"})
    assert r_get.success is True and r_get.data["volume"] == 40

    r_set = await tools.execute("system_audio_display", {"action": "set_volume", "level": 50})
    assert r_set.success is True and r_set.verified is True and r_set.data["volume"] == 50

    r_up = await tools.execute("system_audio_display", {"action": "volume_up", "level": 10})
    assert r_up.success is True and r_up.data["volume"] == 60

    # Mute & ensure volume changes preserve mute state unless unmute requested
    r_mute = await tools.execute("system_audio_display", {"action": "mute"})
    assert r_mute.success is True and r_mute.data["muted"] is True

    r_adj_while_muted = await tools.execute("system_audio_display", {"action": "set_volume", "level": 30})
    assert r_adj_while_muted.success is True
    assert r_adj_while_muted.data["volume"] == 30
    assert r_adj_while_muted.data["muted"] is True  # Mute state preserved

    r_unmute = await tools.execute("system_audio_display", {"action": "unmute"})
    assert r_unmute.success is True and r_unmute.data["muted"] is False

    # Out-of-range percentage rejected cleanly by schema validation
    r_bad = await tools.execute("system_audio_display", {"action": "set_volume", "level": 150})
    assert r_bad.success is False

    # Disconnected audio device fails gracefully without simulated success
    backend.audio_available = False
    r_no_dev = await tools.execute("system_audio_display", {"action": "get_volume"})
    assert r_no_dev.success is False and r_no_dev.verified is False


@pytest.mark.asyncio
async def test_windows_brightness_supported_ambiguous_and_unsupported_monitors(sim_win_sys) -> None:
    backend, _ctrl = sim_win_sys
    tools = create_default_tool_registry()

    r_set = await tools.execute("system_audio_display", {"action": "set_brightness", "level": 70})
    assert r_set.success is True and r_set.verified is True and r_set.data["brightness"] == 70

    r_down = await tools.execute("system_audio_display", {"action": "brightness_down", "level": 20})
    assert r_down.success is True and r_down.data["brightness"] == 50

    # Ambiguous multiple external adjustable monitors without internal primary
    backend.monitors = [
        WindowsMonitorInfo("DISP\\1", "External Display 1", 60, True, is_internal=False),
        WindowsMonitorInfo("DISP\\2", "External Display 2", 80, True, is_internal=False),
    ]
    r_amb = await tools.execute("system_audio_display", {"action": "set_brightness", "level": 40})
    assert r_amb.success is False and r_amb.data.get("ambiguous") is True

    # Monitor without WMI brightness support offers ms-settings:display instead of faking success
    backend.monitors = [WindowsMonitorInfo("EXT\\1", "HDMI Monitor", None, supported=False, is_internal=False)]
    r_unsup = await tools.execute("system_audio_display", {"action": "set_brightness", "level": 50})
    assert r_unsup.success is False and r_unsup.verified is False
    assert r_unsup.data.get("settings_uri") == "ms-settings:display"


# ---------------------------------------------------------------------------
# 5–9. Wi-Fi, Bluetooth, Battery, Unknown/Missing Battery, System Info
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_windows_wifi_and_bluetooth_states_and_permissions(sim_win_sys) -> None:
    backend, _ctrl = sim_win_sys
    tools = create_default_tool_registry()

    r_wifi_st = await tools.execute("system_connectivity", {"feature": "wifi", "action": "status"})
    assert r_wifi_st.success is True and r_wifi_st.data["ssid"] == "Office_WiFi"

    # Permission restricted Wi-Fi toggle returns Settings fallback without fabricating success
    backend.wifi_deny_toggle = True
    r_wifi_deny = await tools.execute("system_connectivity", {"feature": "wifi", "action": "off"})
    assert r_wifi_deny.success is False and r_wifi_deny.verified is False
    assert r_wifi_deny.data["settings_uri"] == "ms-settings:network-wifi"

    # Verification failure when state did not change
    backend.wifi_deny_toggle = False
    backend.wifi_mismatch = True
    r_wifi_mis = await tools.execute("system_connectivity", {"feature": "wifi", "action": "off"})
    assert r_wifi_mis.success is False and r_wifi_mis.verified is False

    # Bluetooth device listing & permission denial
    r_bt_dev = await tools.execute("system_connectivity", {"feature": "bluetooth", "action": "devices"})
    assert r_bt_dev.success is True
    assert any(d["name"] == "Keychron K3" for d in r_bt_dev.data["devices"])

    backend.bt_deny_toggle = True
    r_bt_deny = await tools.execute("system_connectivity", {"feature": "bluetooth", "action": "off"})
    assert r_bt_deny.success is False
    assert r_bt_deny.data["settings_uri"] == "ms-settings:bluetooth"


@pytest.mark.asyncio
async def test_windows_battery_desktop_and_system_info_privacy(sim_win_sys) -> None:
    backend, _ctrl = sim_win_sys
    tools = create_default_tool_registry()

    r_batt = await tools.execute("get_system_info", {"focus": "battery"})
    assert r_batt.success is True and "78%" in r_batt.output and "2h 30m" in r_batt.output

    # Desktop with no battery + unknown percentage handled cleanly with zero fabricated estimates
    backend.battery_info = WindowsBatteryInfo(
        has_battery=False,
        percent=None,
        remaining_seconds=None,
        ac_connected=True,
        status_text="No battery detected (AC desktop power).",
    )
    r_desk = await tools.execute("get_system_info", {"focus": "battery"})
    assert r_desk.success is True
    assert r_desk.data["battery"]["has_battery"] is False
    assert r_desk.data["battery"]["remaining_seconds"] is None

    r_sys = await tools.execute("get_system_info", {"focus": "all"})
    assert r_sys.success is True
    assert "9.4/16.0 GB" in r_sys.output
    assert "serial" not in r_sys.data


# ---------------------------------------------------------------------------
# 10–13 & 16. Screenshot validation, Power confirmation & refusal, Settings URIs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_windows_screenshot_power_confirmations_and_settings_uris(sim_win_sys, tmp_path: Path) -> None:
    backend, _ctrl = sim_win_sys
    tools = create_default_tool_registry(authorized_roots=[tmp_path])

    # Screenshot valid save & unique conflict-safe naming
    r_ss1 = await tools.execute("capture_screenshot", {"directory": str(tmp_path), "filename": "desk.png", "mode": "primary"})
    r_ss2 = await tools.execute("capture_screenshot", {"directory": str(tmp_path), "filename": "desk.png", "mode": "active_window"})
    assert r_ss1.success is True and r_ss1.verified is True
    assert r_ss2.success is True and r_ss2.verified is True
    assert r_ss1.data["path"] != r_ss2.data["path"]

    # Unauthorized screenshot folder rejected
    with pytest.raises(PermissionError):
        await tools.execute("capture_screenshot", {"directory": str(tmp_path.parent), "filename": "bad.png"})

    # Failed capture verification when file cannot be created
    backend.screenshot_create_file = False
    r_ss_fail = await tools.execute("capture_screenshot", {"directory": str(tmp_path), "filename": "fail.png"})
    assert r_ss_fail.success is False and r_ss_fail.verified is False

    # Power confirmations: shutdown/restart/sign_out require explicit confirmation; rejected stays unexecuted
    for act in ("restart", "shutdown", "sign_out"):
        with pytest.raises(ConfirmationRequiredError) as exc_info:
            await tools.execute("power_action", {"action": act}, session_id="pw_sess")
        assert "interrupt" in exc_info.value.approval.summary.lower()
        assert act not in backend.power_calls  # Not executed before approval!

        tools.approvals.deny(exc_info.value.approval.approval_id)
        assert act not in backend.power_calls  # Denied remains unexecuted!

    # Failed OS lock/sleep verification if OS rejects
    backend.power_reject = True
    r_pw_fail = await tools.execute("power_action", {"action": "lock_screen"})
    assert r_pw_fail.success is False and r_pw_fail.verified is False

    # Allowlisted Settings URIs open cleanly; arbitrary URIs blocked
    r_cfg = await tools.execute("open_system_settings", {"page": "windows_update"})
    assert r_cfg.success is True and backend.opened_uris == ["ms-settings:windowsupdate"]
    r_bad_cfg = await tools.execute("open_system_settings", {"page": "cmd://arbitrary"})
    assert r_bad_cfg.success is False


# ---------------------------------------------------------------------------
# 14–15, 17–18. Multilingual recognition, LLM bypass, dependency isolation, macOS parity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hinglish_recognition_llm_bypass_and_isolation(sim_win_sys, tmp_path: Path) -> None:
    # Hinglish & English direct parser coverage
    assert extract_audio_display_request("Volume 30 percent kar do.") == {"action": "set_volume", "level": 30}
    assert extract_audio_display_request("Volume thoda badhao.") == {"action": "volume_up"}
    assert extract_audio_display_request("Volume thoda kam kar do.") == {"action": "volume_down"}
    assert extract_audio_display_request("Mute my laptop.") == {"action": "mute"}
    assert extract_audio_display_request("Brightness 80 percent kar do.") == {"action": "set_brightness", "level": 80}
    assert extract_audio_display_request("Brightness thodi kam karo.") == {"action": "brightness_down"}
    assert extract_system_connectivity_request("Wi-Fi chalu karo.") == {"feature": "wifi", "action": "on"}
    assert extract_system_connectivity_request("Bluetooth band karo.") == {"feature": "bluetooth", "action": "off"}
    assert extract_system_connectivity_request("Which Bluetooth devices are connected?") == {"feature": "bluetooth", "action": "devices"}
    assert extract_system_info_request("Battery kitni bachi hai?") == {"focus": "battery"}
    assert extract_system_info_request("How much memory is available?") == {"focus": "all"}
    assert extract_screenshot_request("Screenshot le lo.") == {"mode": "primary"}
    assert extract_power_action_request("Laptop lock kar do.") == {"action": "lock_screen"}
    assert extract_settings_page_request("Open Wi-Fi settings.") == {"page": "wifi"}
    assert classify_task_request("Brightness 80 percent kar do.").category == "direct_action"

    # Full engine fast-path executes with ZERO Ollama calls
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
        agent_tasks_db_path=str(tmp_path / "tasks.db"),
    )
    engine = JarvisEngine(settings)
    engine.ollama = MagicMock()
    engine.ollama.chat = AsyncMock(side_effect=AssertionError("Direct Windows system commands must not invoke Ollama!"))
    engine.tools = create_default_tool_registry(authorized_roots=[tmp_path])

    for cmd in (
        "Volume 30 percent kar do.",
        "Brightness 80 percent kar do.",
        "Am I connected to Wi-Fi?",
        "Bluetooth band karo.",
        "Battery kitni bachi hai?",
        "Open Wi-Fi settings.",
    ):
        res = await engine._maybe_handle_direct_system_action(
            cmd, session_id="p12_3_fast", identity=engine.active_personality
        )
        assert res is not None and res[0]
    engine.ollama.chat.assert_not_called()

    # Confirmation-gated restart prompts user through ApprovalManager without LLM calls
    res_restart = await engine._maybe_handle_direct_system_action(
        "Restart my laptop.", session_id="p12_3_pw", identity=engine.active_personality
    )
    assert res_restart is not None and res_restart[2] is not None
    assert "confirm" in res_restart[0].lower() or "approve" in res_restart[0].lower()


def test_windows_dependency_isolation_and_macos_preservation(monkeypatch) -> None:
    req_text = (Path(__file__).resolve().parents[1] / "requirements.txt").read_text(encoding="utf-8")
    for pkg in ("pycaw", "comtypes", "WMI"):
        matching = [ln for ln in req_text.splitlines() if ln.strip().startswith(pkg)]
        assert matching and 'sys_platform == "win32"' in matching[0]

    blocked_win = {"pycaw", "comtypes", "wmi"}
    orig_import = builtins.__import__

    def _guard_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".", 1)[0] in blocked_win:
            raise AssertionError(f"Attempted Windows-only import '{name}' during macOS isolation test!")
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guard_import)
    with patch("sys.platform", "darwin"):
        assert get_platform_adapter().os_family == "macos"
        assert extract_audio_display_request("Increase volume") == {"action": "volume_up"}
        assert extract_system_connectivity_request("Turn Wi-Fi on") == {"feature": "wifi", "action": "on"}
