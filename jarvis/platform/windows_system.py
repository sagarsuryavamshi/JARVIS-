"""Windows native system controls backend: audio, brightness, radios, battery, system info, screenshots, power, and Settings (Phase 12.3)."""

from __future__ import annotations

import asyncio
import logging
import os
import platform as _platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Protocol, Sequence, Tuple

import psutil

logger = logging.getLogger("jarvis.platform.windows_system")

DEFAULT_STEP_INCREMENT = 10

WINDOWS_SETTINGS_URIS: Dict[str, Tuple[str, str]] = {
    "display": ("ms-settings:display", "Display"),
    "sound": ("ms-settings:sound", "Sound"),
    "wifi": ("ms-settings:network-wifi", "Wi-Fi"),
    "bluetooth": ("ms-settings:bluetooth", "Bluetooth"),
    "battery": ("ms-settings:batterysaver", "Battery & Power"),
    "power": ("ms-settings:powersleep", "Power & Sleep"),
    "storage": ("ms-settings:storagesense", "Storage"),
    "camera": ("ms-settings:privacy-webcam", "Camera Privacy"),
    "microphone": ("ms-settings:privacy-microphone", "Microphone Privacy"),
    "accessibility": ("ms-settings:easeofaccess", "Accessibility"),
    "apps": ("ms-settings:appsfeatures", "Installed Apps"),
    "windows_update": ("ms-settings:windowsupdate", "Windows Update"),
}

_SYSTEM_INFO_NO_PII_FIELDS = ("cpu_percent", "memory_available_gb", "memory_total_gb", "memory_percent")


@dataclass(frozen=True)
class WindowsAudioState:
    available: bool
    volume: Optional[int] = None
    muted: Optional[bool] = None
    device_name: str = ""
    error: Optional[str] = None


@dataclass(frozen=True)
class WindowsMonitorInfo:
    instance_name: str
    label: str
    current_brightness: Optional[int] = None
    supported: bool = True
    is_internal: bool = True


@dataclass(frozen=True)
class WindowsBrightnessState:
    supported: bool
    brightness: Optional[int] = None
    monitors: Tuple[WindowsMonitorInfo, ...] = ()
    ambiguous: bool = False
    settings_uri: str = "ms-settings:display"
    error: Optional[str] = None


@dataclass(frozen=True)
class WindowsWifiState:
    status: Literal[
        "enabled",
        "disabled",
        "connected",
        "adapter_unavailable",
        "permission_denied",
        "policy_restricted",
        "unknown",
    ]
    enabled: Optional[bool] = None
    connected: Optional[bool] = None
    ssid: Optional[str] = None
    internet_available: Optional[bool] = None
    adapter_name: str = ""
    settings_uri: str = "ms-settings:network-wifi"
    error: Optional[str] = None


@dataclass(frozen=True)
class WindowsBluetoothState:
    available: bool
    enabled: Optional[bool] = None
    connected_devices: Tuple[Dict[str, str], ...] = ()
    permission_denied: bool = False
    policy_restricted: bool = False
    settings_uri: str = "ms-settings:bluetooth"
    error: Optional[str] = None


@dataclass(frozen=True)
class WindowsBatteryInfo:
    has_battery: bool
    percent: Optional[int] = None
    charging: Optional[bool] = None
    ac_connected: Optional[bool] = None
    battery_saver: Optional[bool] = None
    remaining_seconds: Optional[int] = None
    status_text: str = "Unavailable"


@dataclass(frozen=True)
class WindowsPowerResult:
    success: bool
    verified: bool
    message: str
    error: Optional[str] = None
    requires_elevation: bool = False


class WindowsSystemBackend(Protocol):
    """Injectable abstraction over Win32 CoreAudio/WMI/Radios/GDI/Power APIs."""

    def get_audio_state(self) -> WindowsAudioState:
        ...

    def set_volume(self, level: int, *, preserve_mute: bool = True) -> WindowsAudioState:
        ...

    def set_mute(self, muted: bool) -> WindowsAudioState:
        ...

    def list_monitors_brightness(self) -> List[WindowsMonitorInfo]:
        ...

    def set_brightness(self, level: int, *, instance_name: Optional[str] = None) -> WindowsBrightnessState:
        ...

    def get_wifi_state(self) -> WindowsWifiState:
        ...

    def set_wifi_enabled(self, enabled: bool) -> WindowsWifiState:
        ...

    def get_bluetooth_state(self) -> WindowsBluetoothState:
        ...

    def set_bluetooth_enabled(self, enabled: bool) -> WindowsBluetoothState:
        ...

    def get_battery_status(self) -> WindowsBatteryInfo:
        ...

    def get_system_snapshot(self) -> Dict[str, Any]:
        ...

    def capture_screenshot(
        self,
        dest: Path,
        *,
        mode: Literal["primary", "display", "active_window", "selected_window", "region", "full_desktop"] = "primary",
        display_index: int = 0,
        window_id: Optional[int] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        ...

    def execute_power_action(
        self, action: Literal["lock_screen", "sleep", "sleep_display", "shutdown", "restart", "sign_out"]
    ) -> WindowsPowerResult:
        ...

    def open_settings_uri(self, uri: str) -> Tuple[bool, str]:
        ...


class NativeWindowsSystemBackend:
    """Live Windows implementation via documented COM/WMI/WinRT/Win32 APIs (isolated to sys.platform=='win32')."""

    def _check_windows(self, op: str) -> None:
        if sys.platform != "win32":
            raise RuntimeError(f"Native Windows '{op}' can only run on Microsoft Windows.")

    def _get_endpoint_volume(self) -> Tuple[Any, str]:
        self._check_windows("audio")
        from ctypes import POINTER, cast
        from comtypes import CLSCTX_ALL  # type: ignore
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume  # type: ignore

        device = AudioUtilities.GetSpeakers()
        if device is None:
            raise RuntimeError("No default audio output device detected.")
        dev_name = str(getattr(device, "FriendlyName", "") or "Default Speakers")
        interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        return volume, dev_name

    def get_audio_state(self) -> WindowsAudioState:
        if sys.platform != "win32":
            return WindowsAudioState(available=False, error="Windows audio requires Windows.")
        try:
            endpoint, dev_name = self._get_endpoint_volume()
            scalar = float(endpoint.GetMasterVolumeLevelScalar())
            muted = bool(endpoint.GetMute())
            return WindowsAudioState(
                available=True,
                volume=max(0, min(100, int(round(scalar * 100.0)))),
                muted=muted,
                device_name=dev_name,
            )
        except Exception as exc:
            return WindowsAudioState(available=False, error=str(exc))

    def set_volume(self, level: int, *, preserve_mute: bool = True) -> WindowsAudioState:
        if sys.platform != "win32":
            return WindowsAudioState(available=False, error="Windows audio requires Windows.")
        clamped = max(0, min(100, int(level)))
        try:
            endpoint, dev_name = self._get_endpoint_volume()
            prev_muted = bool(endpoint.GetMute())
            endpoint.SetMasterVolumeLevelScalar(clamped / 100.0, None)
            if not preserve_mute and prev_muted:
                endpoint.SetMute(0, None)
            elif preserve_mute:
                # Reassert mute state cleanly only if needed
                cur_m = bool(endpoint.GetMute())
                if cur_m != prev_muted:
                    endpoint.SetMute(1 if prev_muted else 0, None)
            actual = max(0, min(100, int(round(float(endpoint.GetMasterVolumeLevelScalar()) * 100.0))))
            muted = bool(endpoint.GetMute())
            return WindowsAudioState(available=True, volume=actual, muted=muted, device_name=dev_name)
        except Exception as exc:
            return WindowsAudioState(available=False, error=str(exc))

    def set_mute(self, muted: bool) -> WindowsAudioState:
        if sys.platform != "win32":
            return WindowsAudioState(available=False, error="Windows audio requires Windows.")
        try:
            endpoint, dev_name = self._get_endpoint_volume()
            endpoint.SetMute(1 if muted else 0, None)
            actual_m = bool(endpoint.GetMute())
            actual_v = max(0, min(100, int(round(float(endpoint.GetMasterVolumeLevelScalar()) * 100.0))))
            return WindowsAudioState(available=True, volume=actual_v, muted=actual_m, device_name=dev_name)
        except Exception as exc:
            return WindowsAudioState(available=False, error=str(exc))

    def list_monitors_brightness(self) -> List[WindowsMonitorInfo]:
        if sys.platform != "win32":
            return []
        try:
            import wmi  # type: ignore

            c = wmi.WMI(namespace="wmi")
            items = c.WmiMonitorBrightness() or []
            out: List[WindowsMonitorInfo] = []
            for idx, m in enumerate(items):
                inst = str(getattr(m, "InstanceName", f"display-{idx}"))
                cur = int(getattr(m, "CurrentBrightness", 0))
                out.append(
                    WindowsMonitorInfo(
                        instance_name=inst,
                        label=f"Internal Display ({idx + 1})" if idx == 0 else f"Display {idx + 1}",
                        current_brightness=max(0, min(100, cur)),
                        supported=True,
                        is_internal=(idx == 0),
                    )
                )
            return out
        except Exception:
            return []

    def set_brightness(self, level: int, *, instance_name: Optional[str] = None) -> WindowsBrightnessState:
        if sys.platform != "win32":
            return WindowsBrightnessState(supported=False, error="Windows brightness requires Windows.")
        clamped = max(0, min(100, int(level)))
        try:
            import wmi  # type: ignore

            c = wmi.WMI(namespace="wmi")
            methods = c.WmiMonitorBrightnessMethods() or []
            if not methods:
                return WindowsBrightnessState(
                    supported=False,
                    error="No WMI brightness-capable internal display detected (external monitors often require hardware OSD/DDC).",
                )
            target_method = methods[0]
            if instance_name:
                for m in methods:
                    if str(getattr(m, "InstanceName", "")) == instance_name:
                        target_method = m
                        break
            target_method.WmiSetBrightness(clamped, 0)
            monitors = self.list_monitors_brightness()
            cur = monitors[0].current_brightness if monitors else clamped
            return WindowsBrightnessState(
                supported=True,
                brightness=cur,
                monitors=tuple(monitors),
            )
        except Exception as exc:
            return WindowsBrightnessState(supported=False, error=str(exc))

    def get_wifi_state(self) -> WindowsWifiState:
        if sys.platform != "win32":
            return WindowsWifiState(status="unknown", error="Windows Wi-Fi requires Windows.")
        try:
            # Read-only netsh interface query (strictly never requests keys or stored passwords)
            res = subprocess.run(
                ["netsh", "wlan", "show", "interfaces"],
                capture_output=True,
                text=True,
                timeout=4.0,
                check=False,
            )
            txt = (res.stdout or "") + "\n" + (res.stderr or "")
            low = txt.lower()
            if "no wireless interface" in low or "there is no wireless interface" in low:
                return WindowsWifiState(status="adapter_unavailable", enabled=False, connected=False, error="No Wi-Fi adapter found.")
            if "not running" in low and "wlansvc" in low:
                return WindowsWifiState(status="disabled", enabled=False, connected=False, error="WLAN AutoConfig service is stopped.")
            ssid = None
            connected = False
            radio_on: Optional[bool] = None
            iface_name = ""
            for line in txt.splitlines():
                if ":" not in line:
                    continue
                k, v = [p.strip() for p in line.split(":", 1)]
                kl = k.lower()
                if kl == "name" and not iface_name:
                    iface_name = v
                elif kl == "state":
                    connected = v.lower() == "connected"
                elif kl == "ssid" and v and connected:
                    ssid = v
                elif "radio status" in kl:
                    if "software off" in v.lower() or "hardware off" in v.lower():
                        radio_on = False
                    elif "on" in v.lower():
                        radio_on = True
            if radio_on is False:
                return WindowsWifiState(status="disabled", enabled=False, connected=False, adapter_name=iface_name)
            st: Any = "connected" if connected else ("enabled" if res.returncode == 0 else "unknown")
            return WindowsWifiState(
                status=st,
                enabled=True if radio_on is None and res.returncode == 0 else radio_on,
                connected=connected,
                ssid=ssid,
                adapter_name=iface_name,
            )
        except Exception as exc:
            return WindowsWifiState(status="unknown", error=str(exc))

    def set_wifi_enabled(self, enabled: bool) -> WindowsWifiState:
        if sys.platform != "win32":
            return WindowsWifiState(status="unknown", error="Windows Wi-Fi requires Windows.")
        try:
            # Prefer non-elevated Windows.Devices.Radios via PowerShell WinRT projection cleanly if available
            state_enum = "On" if enabled else "Off"
            script = (
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "$null=[Windows.Devices.Radios.Radio,Windows.System.Devices,ContentType=WindowsRuntime]; "
                "$op=[Windows.Devices.Radios.Radio]::GetRadiosAsync(); "
                "while($op.Status -eq 0){Start-Sleep -Milliseconds 15}; "
                "$r=$op.GetResults() | Where-Object {$_.Kind -eq 'WiFi'} | Select-Object -First 1; "
                "if(-not $r){exit 2}; "
                f"$s=$r.SetStateAsync('{state_enum}'); while($s.Status -eq 0){{Start-Sleep -Milliseconds 15}}; "
                "Write-Output $s.GetResults()"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                text=True,
                timeout=6.0,
                check=False,
            )
            out_low = (res.stdout + " " + res.stderr).lower()
            if "deniedbyuser" in out_low or "accessdenied" in out_low or "access is denied" in out_low:
                return WindowsWifiState(
                    status="permission_denied",
                    enabled=None,
                    connected=False,
                    error="Windows denied radio modification permission or UAC policy blocks non-admin toggle.",
                )
            cur = self.get_wifi_state()
            return cur
        except Exception as exc:
            return WindowsWifiState(status="unknown", error=str(exc))

    def get_bluetooth_state(self) -> WindowsBluetoothState:
        if sys.platform != "win32":
            return WindowsBluetoothState(available=False, error="Windows Bluetooth requires Windows.")
        try:
            script = (
                "$null=[Windows.Devices.Radios.Radio,Windows.System.Devices,ContentType=WindowsRuntime]; "
                "$op=[Windows.Devices.Radios.Radio]::GetRadiosAsync(); "
                "while($op.Status -eq 0){Start-Sleep -Milliseconds 15}; "
                "$r=$op.GetResults() | Where-Object {$_.Kind -eq 'Bluetooth'} | Select-Object -First 1; "
                "if(-not $r){Write-Output 'NONE'; exit 0}; "
                "Write-Output $r.State"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            txt = (res.stdout or "").strip().lower()
            if txt == "none":
                return WindowsBluetoothState(available=False, error="No Bluetooth radio detected.")
            if txt in ("on", "off"):
                return WindowsBluetoothState(available=True, enabled=(txt == "on"))
            return WindowsBluetoothState(available=False, error=res.stderr.strip() or "Unable to read Bluetooth radio.")
        except Exception as exc:
            return WindowsBluetoothState(available=False, error=str(exc))

    def set_bluetooth_enabled(self, enabled: bool) -> WindowsBluetoothState:
        if sys.platform != "win32":
            return WindowsBluetoothState(available=False, error="Windows Bluetooth requires Windows.")
        try:
            target = "On" if enabled else "Off"
            script = (
                "$null=[Windows.Devices.Radios.Radio,Windows.System.Devices,ContentType=WindowsRuntime]; "
                "$op=[Windows.Devices.Radios.Radio]::GetRadiosAsync(); "
                "while($op.Status -eq 0){Start-Sleep -Milliseconds 15}; "
                "$r=$op.GetResults() | Where-Object {$_.Kind -eq 'Bluetooth'} | Select-Object -First 1; "
                "if(-not $r){exit 2}; "
                f"$s=$r.SetStateAsync('{target}'); while($s.Status -eq 0){{Start-Sleep -Milliseconds 15}}; "
                "Write-Output $s.GetResults()"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                text=True,
                timeout=6.0,
                check=False,
            )
            low = (res.stdout + " " + res.stderr).lower()
            if "deniedbyuser" in low or "access" in low:
                return WindowsBluetoothState(available=True, enabled=None, permission_denied=True, error="Permission denied.")
            return self.get_bluetooth_state()
        except Exception as exc:
            return WindowsBluetoothState(available=False, error=str(exc))

    def get_battery_status(self) -> WindowsBatteryInfo:
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes

                class SYSTEM_POWER_STATUS(ctypes.Structure):
                    _fields_ = [
                        ("ACLineStatus", wintypes.BYTE),
                        ("BatteryFlag", wintypes.BYTE),
                        ("BatteryLifePercent", wintypes.BYTE),
                        ("SystemStatusFlag", wintypes.BYTE),
                        ("BatteryLifeTime", wintypes.DWORD),
                        ("BatteryFullLifeTime", wintypes.DWORD),
                    ]

                st = SYSTEM_POWER_STATUS()
                if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
                    no_battery = bool(st.BatteryFlag & 128) or st.BatteryFlag == 255
                    if no_battery:
                        return WindowsBatteryInfo(
                            has_battery=False,
                            ac_connected=(st.ACLineStatus == 1) if st.ACLineStatus in (0, 1) else None,
                            status_text="No battery detected (AC desktop power).",
                        )
                    pct = None if st.BatteryLifePercent == 255 else int(st.BatteryLifePercent)
                    charging = bool(st.BatteryFlag & 8) or (st.ACLineStatus == 1 and pct is not None and pct < 100)
                    ac = True if st.ACLineStatus == 1 else (False if st.ACLineStatus == 0 else None)
                    saver = bool(st.SystemStatusFlag & 1)
                    rem = None if st.BatteryLifeTime == 0xFFFFFFFF else int(st.BatteryLifeTime)
                    return WindowsBatteryInfo(
                        has_battery=True,
                        percent=pct,
                        charging=charging,
                        ac_connected=ac,
                        battery_saver=saver,
                        remaining_seconds=rem,
                        status_text=(
                            f"{pct}% ({'charging' if charging else 'on battery'})"
                            if pct is not None
                            else "Battery percentage unknown"
                        ),
                    )
            except Exception:
                pass
        batt = psutil.sensors_battery()
        if batt is None:
            return WindowsBatteryInfo(has_battery=False, status_text="Battery unavailable.")
        rem = None if (batt.secsleft is None or batt.secsleft < 0) else int(batt.secsleft)
        return WindowsBatteryInfo(
            has_battery=True,
            percent=int(round(batt.percent)),
            charging=bool(batt.power_plugged),
            ac_connected=bool(batt.power_plugged),
            remaining_seconds=rem,
            status_text=f"{batt.percent:.0f}% ({'charging' if batt.power_plugged else 'on battery'})",
        )

    def get_system_snapshot(self) -> Dict[str, Any]:
        cpu = psutil.cpu_percent(interval=0.15)
        mem = psutil.virtual_memory()
        drive = os.environ.get("SystemDrive", "C:\\") if sys.platform == "win32" else "/"
        disk = psutil.disk_usage(drive)
        uptime_s = max(0, int(time.time() - psutil.boot_time()))
        return {
            "os": f"{_platform.system()} {_platform.release()}",
            "os_version": _platform.version(),
            "processor": _platform.processor() or _platform.machine(),
            "cpu_percent": round(cpu, 1),
            "memory_total_gb": round(mem.total / (1024 ** 3), 2),
            "memory_available_gb": round(mem.available / (1024 ** 3), 2),
            "memory_used_gb": round(mem.used / (1024 ** 3), 2),
            "memory_percent": round(mem.percent, 1),
            "disk_free_gb": round(disk.free / (1024 ** 3), 2),
            "disk_total_gb": round(disk.total / (1024 ** 3), 2),
            "uptime_seconds": uptime_s,
        }

    def capture_screenshot(
        self,
        dest: Path,
        *,
        mode: Literal["primary", "display", "active_window", "selected_window", "region", "full_desktop"] = "primary",
        display_index: int = 0,
        window_id: Optional[int] = None,
        region: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        if sys.platform != "win32":
            return False, "Windows screenshot capture requires Windows.", {}
        try:
            import ctypes
            from ctypes import wintypes
            from PIL import ImageGrab
            from jarvis.platform.vision_backend import windows_get_displays

            all_screens = mode == "full_desktop"
            bbox: Optional[Tuple[int, int, int, int]] = None
            captured_bounds: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
            target_hwnd: Optional[int] = None

            if mode == "region" and region is not None:
                rx, ry, rw, rh = region
                if rw <= 0 or rh <= 0:
                    return False, "Region width and height must be positive.", {}
                bbox = (int(rx), int(ry), int(rx + rw), int(ry + rh))
                captured_bounds = (float(rx), float(ry), float(rw), float(rh))
            elif mode in ("active_window", "selected_window"):
                hwnd = int(window_id or 0) if mode == "selected_window" else int(ctypes.windll.user32.GetForegroundWindow() or 0)
                if not hwnd:
                    return False, "No target window handle is available to capture.", {}
                # Reject protected display-affinity windows cleanly without bypassing OS policy
                aff = wintypes.DWORD(0)
                if hasattr(ctypes.windll.user32, "GetWindowDisplayAffinity"):
                    if ctypes.windll.user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(aff)) and aff.value != 0:
                        return False, "Target window content is protected against screen capture.", {"protected": True}
                if hasattr(ctypes.windll.user32, "IsIconic") and ctypes.windll.user32.IsIconic(hwnd):
                    return False, "Target window is minimized; restore it before capturing.", {}
                rect = wintypes.RECT()
                if not ctypes.windll.user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                    return False, "Failed to query bounds for target window (not falling back to full desktop).", {}
                w = rect.right - rect.left
                h = rect.bottom - rect.top
                if w <= 10 or h <= 10:
                    return False, "Target window has empty bounds; cannot capture window.", {}
                target_hwnd = hwnd
                bbox = (rect.left, rect.top, rect.right, rect.bottom)
                captured_bounds = (float(rect.left), float(rect.top), float(w), float(h))
            elif mode == "display":
                displays = windows_get_displays()
                if displays:
                    if display_index < 0 or display_index >= len(displays):
                        return False, f"Requested display index {display_index} is unavailable ({len(displays)} detected).", {}
                    d = displays[display_index]
                    dx, dy, dw, dh = int(d["x"]), int(d["y"]), int(d["width"]), int(d["height"])
                    bbox = (dx, dy, dx + dw, dy + dh)
                    captured_bounds = (float(dx), float(dy), float(dw), float(dh))
                    all_screens = True

            img = ImageGrab.grab(bbox=bbox, all_screens=all_screens)
            dest.parent.mkdir(parents=True, exist_ok=True)
            img.save(str(dest), format="PNG")
            return True, f"Screenshot saved to {dest}.", {
                "path": str(dest),
                "width": img.width,
                "height": img.height,
                "mode": mode,
                "window_id": target_hwnd,
                "bounds": captured_bounds or (0.0, 0.0, float(img.width), float(img.height)),
                "size_bytes": dest.stat().st_size,
            }
        except Exception as exc:
            return False, f"Screenshot failed: {exc}", {}

    def execute_power_action(
        self, action: Literal["lock_screen", "sleep", "sleep_display", "shutdown", "restart", "sign_out"]
    ) -> WindowsPowerResult:
        if sys.platform != "win32":
            return WindowsPowerResult(success=False, verified=False, message="Windows power control requires Windows.", error="Unsupported OS")
        import ctypes

        try:
            user32 = ctypes.windll.user32
            if action == "lock_screen":
                ok = bool(user32.LockWorkStation())
                return WindowsPowerResult(success=ok, verified=ok, message="Workstation locked." if ok else "Could not lock workstation.")
            if action in ("sleep", "sleep_display"):
                if action == "sleep_display":
                    # SC_MONITORPOWER (0xF170) to HWND_BROADCAST (0xFFFF), 2 = off
                    ok = bool(user32.PostMessageW(0xFFFF, 0x0112, 0xF170, 2))
                    return WindowsPowerResult(success=ok, verified=ok, message="Display turned off." if ok else "Could not sleep display.")
                ok = bool(ctypes.windll.powrprof.SetSuspendState(0, 0, 0))
                return WindowsPowerResult(success=ok, verified=ok, message="Putting system to sleep." if ok else "Sleep rejected by Windows power policy.")
            if action == "sign_out":
                # EWX_LOGOFF = 0x00000000 (graceful sign out, zero EWX_FORCE)
                ok = bool(user32.ExitWindowsEx(0x00000000, 0))
                return WindowsPowerResult(
                    success=ok,
                    verified=ok,
                    message="Sign-out requested." if ok else "Windows rejected sign-out request.",
                    error=None if ok else "ExitWindowsEx failed",
                )
            if action in ("shutdown", "restart"):
                # Graceful shutdown/restart without forcing unsaved work (never EWX_FORCE)
                flags = 0x00000002 if action == "restart" else 0x00000008
                ok = bool(user32.ExitWindowsEx(flags, 0))
                if not ok:
                    return WindowsPowerResult(
                        success=False,
                        verified=False,
                        message=f"Windows did not authorize {action}; shutdown/restart privilege may be restricted.",
                        error="ExitWindowsEx rejected",
                        requires_elevation=True,
                    )
                return WindowsPowerResult(success=True, verified=True, message=f"Initiating graceful Windows {action}.")
        except Exception as exc:
            return WindowsPowerResult(success=False, verified=False, message=f"Power action failed: {exc}", error=str(exc))
        return WindowsPowerResult(success=False, verified=False, message="Unsupported power action.", error="Unsupported action")

    def open_settings_uri(self, uri: str) -> Tuple[bool, str]:
        if sys.platform != "win32":
            return False, "Windows Settings URIs require Windows."
        allowed_uris = {u for u, _ in WINDOWS_SETTINGS_URIS.values()}
        if uri not in allowed_uris:
            return False, f"Blocked unapproved Settings URI '{uri}'."
        try:
            import ctypes

            rc = int(ctypes.windll.shell32.ShellExecuteW(None, "open", uri, None, None, 1))
            if rc <= 32:
                return False, f"Failed to open Settings URI (code {rc})."
            return True, f"Opened {uri}."
        except Exception as exc:
            return False, str(exc)


def _format_uptime(seconds: int) -> str:
    hrs, rem = divmod(max(0, int(seconds)), 3600)
    mins, _ = divmod(rem, 60)
    days, hrs = divmod(hrs, 24)
    parts: List[str] = []
    if days:
        parts.append(f"{days}d")
    if hrs or days:
        parts.append(f"{hrs}h")
    parts.append(f"{mins}m")
    return " ".join(parts)


class WindowsSystemController:
    """High-level coordinator translating Windows system APIs into verified `ToolResult` payloads."""

    def __init__(
        self,
        *,
        backend: Optional[WindowsSystemBackend] = None,
        default_step: int = DEFAULT_STEP_INCREMENT,
    ) -> None:
        self.backend: WindowsSystemBackend = backend or NativeWindowsSystemBackend()
        self.default_step = max(1, min(50, int(default_step)))

    async def handle_audio_display(
        self,
        *,
        action: str,
        level: Optional[int] = None,
        monitor_target: Optional[str] = None,
    ) -> Dict[str, Any]:
        if action == "get_volume":
            st = await asyncio.to_thread(self.backend.get_audio_state)
            if not st.available or st.volume is None:
                return {
                    "success": False,
                    "verified": False,
                    "output": st.error or "No Windows audio output device is available.",
                    "error": st.error or "Audio endpoint unavailable",
                }
            mute_txt = " (muted)" if st.muted else ""
            dev_txt = f" on {st.device_name}" if st.device_name else ""
            return {
                "success": True,
                "verified": True,
                "output": f"Volume is {st.volume}%{mute_txt}{dev_txt}.",
                "data": {"volume": st.volume, "muted": st.muted, "device_name": st.device_name},
            }

        if action in ("set_volume", "volume_up", "volume_down"):
            cur = await asyncio.to_thread(self.backend.get_audio_state)
            if action == "set_volume":
                if level is None or level < 0 or level > 100:
                    return {
                        "success": False,
                        "verified": False,
                        "output": "Volume level must be between 0 and 100 percent.",
                        "error": "Invalid volume level",
                    }
                target = int(level)
            else:
                if not cur.available or cur.volume is None:
                    return {
                        "success": False,
                        "verified": False,
                        "output": cur.error or "Cannot adjust volume because no audio output device is active.",
                        "error": cur.error or "Audio endpoint unavailable",
                    }
                delta = int(level) if level is not None else self.default_step
                if delta < 0 or delta > 100:
                    return {"success": False, "verified": False, "output": "Relative volume adjustment must be 0-100."}
                target = max(0, min(100, cur.volume + (delta if action == "volume_up" else -delta)))

            # Preserve mute state unless user explicitly unmutes/mutes
            res = await asyncio.to_thread(self.backend.set_volume, target, preserve_mute=True)
            if not res.available or res.volume is None:
                return {
                    "success": False,
                    "verified": False,
                    "output": res.error or "Failed to update Windows volume.",
                    "error": res.error or "Volume set failed",
                }
            mute_note = " (still muted)" if res.muted else ""
            return {
                "success": True,
                "verified": True,
                "output": f"Volume set to {res.volume}%{mute_note}.",
                "data": {"volume": res.volume, "muted": res.muted, "device_name": res.device_name},
            }

        if action in ("mute", "unmute"):
            want_mute = action == "mute"
            res = await asyncio.to_thread(self.backend.set_mute, want_mute)
            if not res.available or res.muted is None:
                return {
                    "success": False,
                    "verified": False,
                    "output": res.error or "Failed to change mute state.",
                    "error": res.error or "Mute control unavailable",
                }
            ok = res.muted == want_mute
            return {
                "success": ok,
                "verified": ok,
                "output": "Audio muted." if res.muted else "Audio unmuted.",
                "data": {"volume": res.volume, "muted": res.muted, "device_name": res.device_name},
                **({} if ok else {"error": "Audio mute state did not match request."}),
            }

        if action == "get_brightness":
            mons = await asyncio.to_thread(self.backend.list_monitors_brightness)
            supported = [m for m in mons if m.supported and m.current_brightness is not None]
            if not supported:
                return {
                    "success": False,
                    "verified": False,
                    "output": (
                        "Display brightness control is unavailable on the connected display(s). "
                        "I can open Display Settings (ms-settings:display) if you'd like."
                    ),
                    "error": "Brightness control unsupported",
                    "data": {"settings_uri": "ms-settings:display"},
                }
            primary = next((m for m in supported if m.is_internal), supported[0])
            return {
                "success": True,
                "verified": True,
                "output": f"Screen brightness is {primary.current_brightness}%.",
                "data": {
                    "brightness": primary.current_brightness,
                    "monitor": primary.label,
                    "monitor_count": len(supported),
                },
            }

        if action in ("set_brightness", "brightness_up", "brightness_down"):
            mons = await asyncio.to_thread(self.backend.list_monitors_brightness)
            supported = [m for m in mons if m.supported]
            if not supported:
                return {
                    "success": False,
                    "verified": False,
                    "output": (
                        "Display brightness control is unavailable on this monitor (external displays often do not expose WMI brightness). "
                        "Would you like me to open Display Settings?"
                    ),
                    "error": "Brightness control unsupported",
                    "data": {"settings_uri": "ms-settings:display"},
                }
            target_mon = supported[0]
            internal = [m for m in supported if m.is_internal]
            if monitor_target:
                match = next((m for m in supported if monitor_target.lower() in m.label.lower()), None)
                if match is None:
                    return {
                        "success": False,
                        "verified": True,
                        "output": f"Could not find display '{monitor_target}'. Available displays: {', '.join(m.label for m in supported)}.",
                        "error": "Unknown monitor target",
                    }
                target_mon = match
            elif len(supported) > 1 and not internal:
                return {
                    "success": False,
                    "verified": True,
                    "output": f"Multiple displays support brightness ({', '.join(m.label for m in supported)}). Which display would you like me to adjust?",
                    "error": "Ambiguous display target",
                    "data": {"ambiguous": True, "monitors": [m.label for m in supported]},
                }
            elif internal:
                target_mon = internal[0]

            if action == "set_brightness":
                if level is None or level < 0 or level > 100:
                    return {"success": False, "verified": False, "output": "Brightness level must be between 0 and 100 percent.", "error": "Invalid brightness"}
                target_val = int(level)
            else:
                if target_mon.current_brightness is None:
                    return {"success": False, "verified": False, "output": "Could not read current screen brightness.", "error": "Brightness unreadable"}
                delta = int(level) if level is not None else self.default_step
                target_val = max(0, min(100, target_mon.current_brightness + (delta if action == "brightness_up" else -delta)))

            res = await asyncio.to_thread(self.backend.set_brightness, target_val, instance_name=target_mon.instance_name)
            if not res.supported or res.brightness is None:
                return {
                    "success": False,
                    "verified": False,
                    "output": res.error or "Failed to update display brightness. Would you like me to open Display Settings?",
                    "error": res.error or "Brightness update failed",
                    "data": {"settings_uri": "ms-settings:display"},
                }
            return {
                "success": True,
                "verified": True,
                "output": f"Display brightness set to {res.brightness}%.",
                "data": {"brightness": res.brightness, "monitor": target_mon.label},
            }

        return {"success": False, "verified": False, "output": f"Unsupported audio/display action '{action}'."}

    async def handle_connectivity(self, *, feature: str, action: str) -> Dict[str, Any]:
        if feature == "wifi":
            if action == "status":
                st = await asyncio.to_thread(self.backend.get_wifi_state)
                if st.status == "adapter_unavailable":
                    return {"success": False, "verified": True, "output": "No Wi-Fi adapter is available on this computer.", "error": st.error or "Adapter unavailable", "data": {"wifi_status": st.status}}
                if st.status == "connected":
                    net = f" to {st.ssid}" if st.ssid else ""
                    inet = " (internet reachable)" if st.internet_available else (" (no internet access)" if st.internet_available is False else "")
                    return {
                        "success": True,
                        "verified": True,
                        "output": f"Wi-Fi is connected{net}{inet}.",
                        "data": {"wifi": True, "connected": True, "ssid": st.ssid, "internet_available": st.internet_available, "wifi_status": st.status},
                    }
                if st.status == "disabled":
                    return {"success": True, "verified": True, "output": "Wi-Fi is turned off.", "data": {"wifi": False, "connected": False, "wifi_status": st.status}}
                if st.status == "enabled":
                    return {"success": True, "verified": True, "output": "Wi-Fi is on, but not connected to any network.", "data": {"wifi": True, "connected": False, "wifi_status": st.status}}
                return {"success": False, "verified": False, "output": st.error or "Unable to determine Wi-Fi status.", "error": st.error or "Wi-Fi unknown", "data": {"wifi_status": st.status, "settings_uri": st.settings_uri}}

            if action == "open_settings":
                ok, detail = await asyncio.to_thread(self.backend.open_settings_uri, "ms-settings:network-wifi")
                return {
                    "success": ok,
                    "verified": ok,
                    "output": "Opened Windows Wi-Fi Settings (radio state unchanged)." if ok else detail,
                    "data": {"opened_settings": ok, "settings_uri": "ms-settings:network-wifi"},
                    **({} if ok else {"error": detail}),
                }

            want_on = action == "on"
            res = await asyncio.to_thread(self.backend.set_wifi_enabled, want_on)
            if res.status in ("permission_denied", "policy_restricted", "adapter_unavailable"):
                return {
                    "success": False,
                    "verified": False,
                    "output": f"{res.error or 'Wi-Fi control restricted by Windows.'} You can change it in Wi-Fi Settings ({res.settings_uri}).",
                    "error": res.error or res.status,
                    "data": {"wifi_status": res.status, "settings_uri": res.settings_uri},
                }
            matched = (res.enabled == want_on) if res.enabled is not None else False
            if not matched:
                return {
                    "success": False,
                    "verified": False,
                    "output": f"Could not verify Wi-Fi turned {'on' if want_on else 'off'}. Would you like me to open Wi-Fi Settings?",
                    "error": "Wi-Fi verification failed",
                    "data": {"wifi": res.enabled, "wifi_status": res.status, "settings_uri": res.settings_uri},
                }
            return {
                "success": True,
                "verified": True,
                "output": f"Wi-Fi turned {'on' if want_on else 'off'}.",
                "data": {"wifi": res.enabled, "connected": res.connected, "wifi_status": res.status},
            }

        if feature == "bluetooth":
            if action in ("status", "devices"):
                st = await asyncio.to_thread(self.backend.get_bluetooth_state)
                if not st.available:
                    return {"success": False, "verified": True, "output": st.error or "No Bluetooth radio is available on this computer.", "error": st.error or "Bluetooth unavailable", "data": {"bluetooth": False}}
                devs = list(st.connected_devices)
                if action == "devices":
                    if not st.enabled:
                        return {"success": True, "verified": True, "output": "Bluetooth is off, so no devices are connected.", "data": {"bluetooth": False, "devices": []}}
                    if not devs:
                        return {"success": True, "verified": True, "output": "Bluetooth is on, with no connected devices reported.", "data": {"bluetooth": True, "devices": []}}
                    names = ", ".join(d.get("name", "Device") for d in devs)
                    return {"success": True, "verified": True, "output": f"Connected Bluetooth devices: {names}.", "data": {"bluetooth": True, "devices": devs}}
                dev_note = f" Connected: {', '.join(d.get('name', 'Device') for d in devs)}." if (st.enabled and devs) else ""
                return {
                    "success": True,
                    "verified": True,
                    "output": f"Bluetooth is {'on' if st.enabled else 'off'}.{dev_note}",
                    "data": {"bluetooth": st.enabled, "devices": devs},
                }

            if action == "open_settings":
                ok, detail = await asyncio.to_thread(self.backend.open_settings_uri, "ms-settings:bluetooth")
                return {
                    "success": ok,
                    "verified": ok,
                    "output": "Opened Windows Bluetooth Settings (radio state unchanged)." if ok else detail,
                    "data": {"opened_settings": ok, "settings_uri": "ms-settings:bluetooth"},
                }

            want_on = action == "on"
            res = await asyncio.to_thread(self.backend.set_bluetooth_enabled, want_on)
            if res.permission_denied or res.policy_restricted or not res.available:
                return {
                    "success": False,
                    "verified": False,
                    "output": f"{res.error or 'Bluetooth control is restricted or unavailable.'} Would you like me to open Bluetooth Settings ({res.settings_uri})?",
                    "error": res.error or "Bluetooth restricted",
                    "data": {"settings_uri": res.settings_uri, "permission_denied": res.permission_denied},
                }
            matched = res.enabled == want_on
            return {
                "success": matched,
                "verified": matched,
                "output": f"Bluetooth turned {'on' if want_on else 'off'}." if matched else f"Bluetooth remained {'on' if res.enabled else 'off'}.",
                "data": {"bluetooth": res.enabled, "devices": list(res.connected_devices)},
                **({} if matched else {"error": "Bluetooth state verification did not match target."}),
            }

        return {
            "success": False,
            "verified": False,
            "output": f"Connectivity feature '{feature}' is not supported on Windows.",
            "error": "Unsupported Windows connectivity feature",
        }

    async def handle_system_info(self, *, focus: Optional[str] = None) -> Dict[str, Any]:
        batt = await asyncio.to_thread(self.backend.get_battery_status)
        snap = await asyncio.to_thread(self.backend.get_system_snapshot)

        batt_data: Dict[str, Any] = {
            "has_battery": batt.has_battery,
            "percent": batt.percent,
            "charging": batt.charging,
            "ac_connected": batt.ac_connected,
            "battery_saver": batt.battery_saver,
            "remaining_seconds": batt.remaining_seconds,
        }
        payload = {**snap, "battery": batt_data, "uptime_human": _format_uptime(int(snap.get("uptime_seconds", 0)))}

        if focus == "battery":
            if not batt.has_battery:
                return {
                    "success": True,
                    "verified": True,
                    "output": batt.status_text or "No battery detected; running on AC desktop power.",
                    "data": payload,
                }
            rem_note = ""
            if batt.remaining_seconds is not None and batt.remaining_seconds > 0 and not batt.charging:
                hrs, rem = divmod(batt.remaining_seconds, 3600)
                mins = rem // 60
                rem_note = f", estimated {hrs}h {mins}m remaining"
            elif not batt.charging:
                rem_note = " (remaining time unavailable)"
            saver_note = ", Battery Saver active" if batt.battery_saver else ""
            pct_str = f"{batt.percent}%" if batt.percent is not None else "unknown"
            state_str = "charging" if batt.charging else ("on AC power" if batt.ac_connected else "discharging")
            return {
                "success": True,
                "verified": True,
                "output": f"Battery is at {pct_str} ({state_str}{rem_note}{saver_note}).",
                "data": payload,
            }

        batt_part = batt.status_text if not batt.has_battery else f"{batt.percent if batt.percent is not None else 'Unknown'}% ({'charging' if batt.charging else 'on battery'})"
        summary = (
            f"OS: {snap.get('os', 'Windows')} | Processor: {snap.get('processor', 'Unknown')} | "
            f"CPU: {snap.get('cpu_percent', 0)}% | RAM: {snap.get('memory_available_gb', 0)}/{snap.get('memory_total_gb', 0)} GB free | "
            f"Storage: {snap.get('disk_free_gb', 0)}/{snap.get('disk_total_gb', 0)} GB free | "
            f"Uptime: {payload['uptime_human']} | Battery: {batt_part}"
        )
        return {"success": True, "verified": True, "output": summary, "data": payload}

    async def handle_screenshot(
        self,
        *,
        filename: Optional[str] = None,
        directory: Optional[str] = None,
        mode: Literal["primary", "display", "active_window", "full_desktop"] = "primary",
        display_index: int = 0,
        authorized_roots: Optional[Sequence[Path]] = None,
    ) -> Dict[str, Any]:
        from jarvis.platform.windows_apps import resolve_windows_known_folder
        from jarvis.tools.files import unique_conflict_safe_path
        from jarvis.tools.security import default_authorized_roots, validate_path

        roots = list(authorized_roots) if authorized_roots is not None else default_authorized_roots()
        dest_dir_raw = directory
        if not dest_dir_raw:
            pic = resolve_windows_known_folder("Pictures")
            dest_dir_raw = str(pic) if (pic is not None and pic.exists()) else str(Path.home() / "Desktop")
        elif dest_dir_raw.strip().lower() in ("pictures", "my pictures", "desktop", "documents", "downloads"):
            kf = resolve_windows_known_folder(dest_dir_raw)
            if kf is not None:
                dest_dir_raw = str(kf)

        valid_dir = validate_path(dest_dir_raw, authorized_roots=roots)
        valid_dir.mkdir(parents=True, exist_ok=True)
        base_name = os.path.basename((filename or "").strip()) or f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        if not base_name.lower().endswith(".png"):
            base_name += ".png"
        candidate_path = validate_path(str(valid_dir / base_name), authorized_roots=roots)
        final_dest = unique_conflict_safe_path(candidate_path)

        ok, msg, data = await asyncio.to_thread(
            self.backend.capture_screenshot,
            final_dest,
            mode=mode,
            display_index=display_index,
        )
        if not ok or not final_dest.is_file() or final_dest.stat().st_size <= 0:
            return {
                "success": False,
                "verified": False,
                "output": msg or "Screenshot capture could not produce a valid image file.",
                "error": msg or "Screenshot unverified",
            }
        return {"success": True, "verified": True, "output": f"Screenshot saved to {final_dest}.", "data": data}

    async def handle_power_action(
        self, action: Literal["lock_screen", "sleep", "sleep_display", "shutdown", "restart", "sign_out"]
    ) -> Dict[str, Any]:
        res = await asyncio.to_thread(self.backend.execute_power_action, action)
        return {
            "success": res.success,
            "verified": res.verified,
            "output": res.message,
            "error": res.error,
            "data": {"action": action, "requires_elevation": res.requires_elevation},
        }

    async def handle_open_settings(self, page: str) -> Dict[str, Any]:
        key = (page or "").strip().lower()
        if key not in WINDOWS_SETTINGS_URIS:
            return {
                "success": False,
                "verified": False,
                "output": f"Unsupported Windows Settings page '{page}'.",
                "error": "Unapproved Settings destination",
            }
        uri, label = WINDOWS_SETTINGS_URIS[key]
        ok, detail = await asyncio.to_thread(self.backend.open_settings_uri, uri)
        if not ok:
            return {"success": False, "verified": False, "output": detail, "error": detail, "data": {"uri": uri}}
        return {
            "success": True,
            "verified": True,
            "output": f"Opened Windows {label} Settings.",
            "data": {"page": key, "uri": uri},
        }


_DEFAULT_WIN_SYS_CONTROLLER: Optional[WindowsSystemController] = None


def get_windows_system_controller() -> WindowsSystemController:
    global _DEFAULT_WIN_SYS_CONTROLLER
    if _DEFAULT_WIN_SYS_CONTROLLER is None:
        _DEFAULT_WIN_SYS_CONTROLLER = WindowsSystemController()
    return _DEFAULT_WIN_SYS_CONTROLLER


def set_windows_system_controller(controller: Optional[WindowsSystemController]) -> None:
    global _DEFAULT_WIN_SYS_CONTROLLER
    _DEFAULT_WIN_SYS_CONTROLLER = controller
