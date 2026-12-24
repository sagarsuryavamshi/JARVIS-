"""Tests for verified volume, brightness, timer, alarm, and pre-prefix app launching."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest

from jarvis.config import Settings
from jarvis.core.engine import (
    JarvisEngine,
    extract_app_launch_request,
    extract_audio_display_request,
    extract_system_connectivity_request,
    extract_timer_alarm_request,
)
from jarvis.tools.timers import TimerAlarmManager, parse_alarm_datetime, parse_duration_seconds


def test_pre_app_prefix_and_audio_display_and_timer_parsers() -> None:
    assert extract_app_launch_request("Open the application VS code.") == ("VS code", True, "open")

    # Brightness & Volume: "to N%" sets absolute target; "by N%" or bare increase/decrease steps relatively
    assert extract_audio_display_request("set the brightness to 75.") == {"action": "set_brightness", "level": 75}
    assert extract_audio_display_request("increase the brightness to 50%") == {"action": "set_brightness", "level": 50}
    assert extract_audio_display_request("decrease the brightness to 20%") == {"action": "set_brightness", "level": 20}
    assert extract_audio_display_request("increase the brightness") == {"action": "brightness_up"}
    assert extract_audio_display_request("decrease brightness by 20") == {"action": "brightness_down", "level": 20}
    assert extract_audio_display_request("Set the volume to 100%") == {"action": "set_volume", "level": 100}
    assert extract_audio_display_request("increase the volume to 80%") == {"action": "set_volume", "level": 80}
    assert extract_audio_display_request("decrease the volume to 25%") == {"action": "set_volume", "level": 25}
    assert extract_audio_display_request("increase the volume") == {"action": "volume_up"}
    assert extract_audio_display_request("lower the volume") == {"action": "volume_down"}
    assert extract_audio_display_request("mute audio") == {"action": "mute"}
    assert extract_audio_display_request("mute the microphone") is None
    assert extract_audio_display_request("how do i change brightness?") is None

    # Connectivity & Dark Mode
    assert extract_system_connectivity_request("turn on bluetooth") == {"feature": "bluetooth", "action": "on"}
    assert extract_system_connectivity_request("enable bluetooth mode") == {"feature": "bluetooth", "action": "on"}
    assert extract_system_connectivity_request("turn off bluetooth") == {"feature": "bluetooth", "action": "off"}
    assert extract_system_connectivity_request("enable airdrop mode") == {"feature": "airdrop", "action": "on"}
    assert extract_system_connectivity_request("set airdrop to contacts only") == {"feature": "airdrop", "action": "contacts_only"}
    assert extract_system_connectivity_request("turn off airdrop") == {"feature": "airdrop", "action": "off"}
    assert extract_system_connectivity_request("enable wi-fi") == {"feature": "wifi", "action": "on"}
    assert extract_system_connectivity_request("turn off wifi") == {"feature": "wifi", "action": "off"}
    assert extract_system_connectivity_request("enable dark mode") == {"feature": "dark_mode", "action": "on"}
    assert extract_system_connectivity_request("Set the system theme to dark mode.") == {"feature": "dark_mode", "action": "on"}
    assert extract_system_connectivity_request("switch to light mode") == {"feature": "dark_mode", "action": "off"}
    assert extract_system_connectivity_request("how do i enable bluetooth?") is None

    # Durations & Alarms
    assert parse_duration_seconds("Set the timer for two minutes") == 120
    assert parse_duration_seconds("half an hour") == 1800
    assert parse_duration_seconds("1 hour 15 minutes") == 4500

    ref = datetime(2026, 12, 24, 22, 25, 0)
    assert parse_alarm_datetime("set an alarm for this hour", now=ref) == datetime(2026, 12, 24, 23, 0, 0)
    assert parse_alarm_datetime("Set an alarm for 11.30 pm.", now=ref) == datetime(2026, 12, 24, 23, 30, 0)
    assert parse_alarm_datetime("7 am", now=ref) == datetime(2026, 12, 25, 7, 0, 0)

    assert extract_timer_alarm_request("Set the timer for two minutes") == {
        "action": "set_timer",
        "duration_seconds": 120,
    }
    assert extract_timer_alarm_request("Set an alarm for 11.30 pm.") == {
        "action": "set_alarm",
        "alarm_time": "Set an alarm for 11.30 pm.",
    }
    assert extract_timer_alarm_request("list active timers") == {"action": "list"}
    assert extract_timer_alarm_request("cancel the timer") == {"action": "cancel", "kind": "timer"}


@pytest.mark.asyncio
async def test_timer_alarm_manager_fires_and_cancels(tmp_path: Path) -> None:
    mgr = TimerAlarmManager(db_path=tmp_path / "timers.db")
    fired = []

    async def _on_fire(entry) -> None:
        fired.append(entry.entry_id)

    mgr.subscribe(_on_fire)
    try:
        with patch("jarvis.tools.timers._notify_os_and_chime"):
            entry = await mgr.create_timer(1, label="quick test")
            active = await mgr.list_entries(active_only=True)
            assert len(active) == 1 and active[0].entry_id == entry.entry_id

            await asyncio.sleep(1.25)
            assert entry.entry_id in fired
            assert await mgr.list_entries(active_only=True) == []

            # Cancel before firing
            alm = await mgr.create_alarm(datetime(2099, 1, 1, 7, 0), label="morning")
            cancelled = await mgr.cancel_entries(kind="alarm")
            assert len(cancelled) == 1 and cancelled[0].entry_id == alm.entry_id
    finally:
        await mgr.shutdown()


@pytest.mark.asyncio
async def test_engine_executes_brightness_volume_timer_and_alarm_tools(tmp_path: Path) -> None:
    settings = Settings(
        identity_config_path=str(tmp_path / "identity.json"),
        personalities_config_path=str(tmp_path / "personalities.json"),
        memory_db_path=str(tmp_path / "memory.db"),
        agent_db_path=str(tmp_path / "agent.db"),
        conversations_db_path=str(tmp_path / "conversations.db"),
    )
    engine = JarvisEngine(settings)

    class _ProcRes:
        def __init__(self, code: int = 0, stdout: str = "", stderr: str = "") -> None:
            self.returncode = code
            self.stdout = stdout
            self.stderr = stderr

    try:
        with (
            patch("jarvis.tools.macos._set_display_brightness", side_effect=lambda lvl: lvl) as mock_bright,
            patch("jarvis.tools.macos._run_applescript", return_value=_ProcRes(0)),
            patch("jarvis.tools.macos._get_volume_state", return_value=(100, False, None)),
        ):
            r1 = await engine.chat("set the brightness to 75.", session_id="ctrl-1")
            assert "75%" in r1.content
            assert r1.tools_used == ["system_audio_display"]
            mock_bright.assert_called_with(75)

            r_abs = await engine.chat("increase the brightness to 50%", session_id="ctrl-1")
            assert "50%" in r_abs.content
            assert r_abs.tools_used == ["system_audio_display"]
            mock_bright.assert_called_with(50)

            r_dec = await engine.chat("decrease the brightness to 20%", session_id="ctrl-1")
            assert "20%" in r_dec.content
            mock_bright.assert_called_with(20)

            r2 = await engine.chat("Set the volume to 100%", session_id="ctrl-1")
            assert "100%" in r2.content
            assert r2.tools_used == ["system_audio_display"]

        # Bluetooth & AirDrop verified execution
        with (
            patch("jarvis.tools.macos._set_bluetooth_power_native", return_value=True) as mock_bt,
            patch("jarvis.tools.macos._get_bluetooth_power_native", return_value=True),
            patch("jarvis.tools.macos._find_wifi_device", return_value="en0"),
            patch("jarvis.tools.macos._get_wifi_power", return_value=True),
            patch("jarvis.tools.macos._run_exec", return_value=_ProcRes(0)),
            patch("jarvis.tools.macos._get_airdrop_mode", return_value="Everyone"),
        ):
            rb = await engine.chat("turn on bluetooth", session_id="ctrl-1")
            assert "Bluetooth turned on" in rb.content
            assert rb.tools_used == ["system_connectivity"]
            mock_bt.assert_called_with(True)

            ra = await engine.chat("enable airdrop mode", session_id="ctrl-1")
            assert "AirDrop set to Everyone" in ra.content
            assert ra.tools_used == ["system_connectivity"]

        # Real timer & alarm creation through engine.chat_stream
        t_chunks, t_tools = [], []
        async for ev in engine.chat_stream("Set the timer for two minutes", session_id="ctrl-2", temporary=True):
            if ev.content:
                t_chunks.append(ev.content)
            if ev.tools_used:
                t_tools.extend(ev.tools_used)
        assert "2 minutes" in "".join(t_chunks)
        assert t_tools == ["manage_timer_alarm"]

        a_chunks, a_tools = [], []
        async for ev in engine.chat_stream("set an alarm for this hour", session_id="ctrl-2", temporary=True):
            if ev.content:
                a_chunks.append(ev.content)
            if ev.tools_used:
                a_tools.extend(ev.tools_used)
        assert "Alarm set for" in "".join(a_chunks)
        assert a_tools == ["manage_timer_alarm"]

        entries = await engine.timers.list_entries(active_only=True)
        assert len(entries) == 2
        await engine.timers.cancel_entries(target_id="all")
    finally:
        await engine.shutdown()
