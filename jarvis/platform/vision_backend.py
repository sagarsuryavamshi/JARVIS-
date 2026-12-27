"""Cross-platform camera discovery, display detection, and vision permission checks (Phase 12.5)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from jarvis.platform.detection import detect_linux_session_metadata, detect_platform_info

logger = logging.getLogger("jarvis.platform.vision")

CameraCategory = Literal["builtin", "usb", "external", "virtual", "unknown"]


@dataclass(frozen=True)
class CameraDescriptor:
    """Stable cross-platform camera metadata discovered without activating capture hardware."""

    index: int
    device_id: str
    name: str
    backend: str
    category: CameraCategory = "unknown"
    available: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CameraSelectionResult:
    """Outcome of resolving a requested camera according to user preference & fallback policy."""

    camera: Optional[CameraDescriptor]
    source: Literal["user_selected", "default", "auto_fallback", "unavailable"]
    requires_user_notice: bool = False
    reason: str = ""


def _classify_camera_category(name: str) -> CameraCategory:
    low = (name or "").lower()
    if any(k in low for k in ("obs", "virtual", "snap camera", "camtwist", "manycam", "ndi")):
        return "virtual"
    if any(k in low for k in ("continuity", "iphone", "ipad", "usb", "logitech", "brio", "c920", "c922", "elgato", "anker", "razer", "webcam")):
        return "usb"
    if any(k in low for k in ("facetime", "integrated", "built-in", "internal", "macbook", "ir camera", "hd user facing")):
        return "builtin"
    if any(k in low for k in ("hdmi", "capture", "cam link", "external", "studio display")):
        return "external"
    return "unknown"


def _make_camera_id(index: int, name: str, unique_id: Optional[str] = None) -> str:
    if unique_id and unique_id.strip():
        clean_uid = re.sub(r"[^a-zA-Z0-9:._-]+", "_", unique_id.strip())
        return f"cam:{clean_uid}"
    norm = re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_") or "camera"
    return f"cam:{norm}:{max(0, int(index))}"


def preferred_camera_cv_backends(os_family: Optional[str] = None) -> Tuple[str, ...]:
    """Return ordered OpenCV VideoCapture backend constant names for the host OS."""
    fam = os_family or detect_platform_info().os_family
    if fam == "macos":
        return ("CAP_AVFOUNDATION", "CAP_ANY")
    if fam == "windows":
        return ("CAP_MSMF", "CAP_DSHOW", "CAP_ANY")
    return ("CAP_V4L2", "CAP_ANY")


def check_camera_permission_status(os_family: Optional[str] = None) -> Dict[str, Any]:
    """Inspect camera permission state non-destructively (never triggers unwanted OS prompts)."""
    fam = os_family or detect_platform_info().os_family
    if fam == "macos" and sys.platform == "darwin":
        try:
            import AVFoundation  # type: ignore

            code = int(AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeVideo))
            status = {0: "not_requested", 1: "restricted", 2: "denied", 3: "granted"}.get(code, "unknown")
            return {
                "status": status,
                "granted": status == "granted",
                "backend": "avfoundation",
                "settings_url": "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera",
            }
        except Exception:
            pass
        return {
            "status": "unknown",
            "granted": False,
            "backend": "avfoundation",
            "settings_url": "x-apple.systempreferences:com.apple.preference.security?Privacy_Camera",
        }

    if fam == "windows":
        if sys.platform == "win32":
            try:
                import winreg  # type: ignore

                key_path = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\webcam"
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as k:
                    val, _ = winreg.QueryValueEx(k, "Value")
                    low = str(val or "").strip().lower()
                    granted = low == "allow"
                    status = "granted" if granted else ("denied" if low == "deny" else "unknown")
                    return {
                        "status": status,
                        "granted": granted,
                        "backend": "media_foundation",
                        "settings_url": "ms-settings:privacy-webcam",
                    }
            except Exception:
                pass
        return {
            "status": "unknown",
            "granted": True,
            "backend": "media_foundation",
            "settings_url": "ms-settings:privacy-webcam",
        }

    # Linux: user session permissions on /dev/video* (video group / udev ACL)
    v4l_devs = sorted(Path("/dev").glob("video*")) if Path("/dev").exists() else []
    if v4l_devs:
        readable = any(os.access(p, os.R_OK | os.W_OK) for p in v4l_devs)
        return {
            "status": "granted" if readable else "denied",
            "granted": readable,
            "backend": "v4l2",
            "settings_url": None,
        }
    return {
        "status": "unknown",
        "granted": True,
        "backend": "v4l2",
        "settings_url": None,
    }


def check_screen_permission_status(os_family: Optional[str] = None) -> Dict[str, Any]:
    """Inspect screen capture capability and permission status without triggering dialogs."""
    fam = os_family or detect_platform_info().os_family
    if fam == "macos" and sys.platform == "darwin":
        try:
            import Quartz  # type: ignore

            if hasattr(Quartz, "CGPreflightScreenCaptureAccess"):
                ok = bool(Quartz.CGPreflightScreenCaptureAccess())
                return {
                    "status": "granted" if ok else "not_requested",
                    "granted": ok,
                    "backend": "screencapture",
                    "settings_url": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
                }
        except Exception:
            pass
        return {
            "status": "unknown",
            "granted": False,
            "backend": "screencapture",
            "settings_url": "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture",
        }

    if fam == "windows":
        return {
            "status": "granted",
            "granted": True,
            "backend": "windows_gdi_capture",
            "settings_url": None,
            "note": "Protected DRM/UAC secure desktop windows remain excluded by Windows policy.",
        }

    ds, de = detect_linux_session_metadata()
    return {
        "status": "granted" if (ds in ("x11", "wayland")) else "unknown",
        "granted": True,
        "backend": f"linux_{ds or 'unknown'}",
        "display_server": ds,
        "desktop_environment": de,
        "settings_url": None,
    }


def _enumerate_windows_cameras_non_activating() -> List[CameraDescriptor]:
    """Discover Windows camera names cleanly via registry/device classes without opening capture streams."""
    if sys.platform != "win32":
        return []
    found: List[CameraDescriptor] = []
    try:
        import winreg  # type: ignore

        # USB Video Class / Image class PnP FriendlyNames
        class_guids = (
            r"SYSTEM\CurrentControlSet\Control\DeviceClasses\{e5323777-f976-4f5b-9b55-b94699c46e44}",
            r"SYSTEM\CurrentControlSet\Control\DeviceClasses\{65e8773d-8f56-11d0-a3b9-00a0c9223196}",
        )
        seen_names: set[str] = set()
        for root_key in class_guids:
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root_key) as cls_h:
                    idx = 0
                    while idx < 32:
                        try:
                            sub_name = winreg.EnumKey(cls_h, idx)
                            idx += 1
                        except OSError:
                            break
                        try:
                            with winreg.OpenKey(cls_h, f"{sub_name}\\#\\Device Parameters") as param_h:
                                friendly, _ = winreg.QueryValueEx(param_h, "FriendlyName")
                                cname = str(friendly or "").strip()
                                if cname and cname.lower() not in seen_names:
                                    seen_names.add(cname.lower())
                                    c_idx = len(found)
                                    found.append(
                                        CameraDescriptor(
                                            index=c_idx,
                                            device_id=_make_camera_id(c_idx, cname, sub_name),
                                            name=cname,
                                            backend="media_foundation",
                                            category=_classify_camera_category(cname),
                                        )
                                    )
                        except OSError:
                            continue
            except OSError:
                continue
    except Exception as exc:
        logger.debug("Windows camera registry inspection skipped: %s", exc)
    return found


def enumerate_camera_devices(
    *,
    os_family: Optional[str] = None,
    probe_opencv_fallback: bool = False,
) -> List[CameraDescriptor]:
    """Discover local cameras without activating camera hardware during normal checks/startup."""
    fam = os_family or detect_platform_info().os_family
    devices: List[CameraDescriptor] = []

    if fam == "macos" and sys.platform == "darwin":
        try:
            import AVFoundation  # type: ignore

            av_devs = AVFoundation.AVCaptureDevice.devicesWithMediaType_(AVFoundation.AVMediaTypeVideo) or []
            for idx, dev in enumerate(av_devs):
                name = str(dev.localizedName())
                uid = str(dev.uniqueID())
                devices.append(
                    CameraDescriptor(
                        index=idx,
                        device_id=_make_camera_id(idx, name, uid),
                        name=name,
                        backend="avfoundation",
                        category=_classify_camera_category(name),
                    )
                )
            if devices:
                return devices
        except Exception:
            pass

    elif fam == "windows":
        devices = _enumerate_windows_cameras_non_activating()
        if devices:
            return devices

    elif fam == "linux":
        v4l_sys = Path("/sys/class/video4linux")
        if v4l_sys.is_dir():
            for entry in sorted(v4l_sys.iterdir()):
                if not entry.name.startswith("video"):
                    continue
                try:
                    c_idx = int(entry.name.replace("video", ""))
                except ValueError:
                    continue
                name_file = entry / "name"
                cname = name_file.read_text(encoding="utf-8", errors="ignore").strip() if name_file.is_file() else f"Camera {c_idx}"
                devices.append(
                    CameraDescriptor(
                        index=c_idx,
                        device_id=_make_camera_id(c_idx, cname),
                        name=cname or f"Camera {c_idx}",
                        backend="v4l2",
                        category=_classify_camera_category(cname),
                    )
                )
            if devices:
                return devices

    if probe_opencv_fallback:
        try:
            import cv2  # type: ignore

            for idx in range(3):
                cap = cv2.VideoCapture(idx)
                try:
                    if cap is not None and cap.isOpened():
                        devices.append(
                            CameraDescriptor(
                                index=idx,
                                device_id=_make_camera_id(idx, f"Camera {idx}"),
                                name=f"Camera {idx}",
                                backend="opencv",
                                category="unknown",
                            )
                        )
                finally:
                    if cap is not None:
                        cap.release()
        except Exception:
            pass
    return devices


def resolve_preferred_camera(
    cameras: Sequence[CameraDescriptor],
    *,
    preferred: Optional[Union[int, str]] = None,
    auto_fallback: bool = False,
) -> CameraSelectionResult:
    """Resolve user-selected camera first, never switching hardware silently if explicitly pinned."""
    available = [c for c in cameras if c.available]
    if not available:
        return CameraSelectionResult(
            camera=None,
            source="unavailable",
            requires_user_notice=True,
            reason="No camera hardware was detected on this device.",
        )

    if preferred is not None and str(preferred).strip() != "":
        if isinstance(preferred, int):
            matched = next((c for c in available if c.index == preferred), None)
            pref_label = f"camera index {preferred}"
        else:
            pref_str = str(preferred).strip()
            matched = next((c for c in available if c.device_id == pref_str), None)
            if matched is None and pref_str.isdigit():
                p_idx = int(pref_str)
                matched = next((c for c in available if c.index == p_idx), None)
            if matched is None:
                low = pref_str.lower()
                matched = next((c for c in available if low in c.name.lower()), None)
            pref_label = f"camera '{pref_str}'"

        if matched is not None:
            return CameraSelectionResult(camera=matched, source="user_selected")

        if not auto_fallback:
            return CameraSelectionResult(
                camera=None,
                source="unavailable",
                requires_user_notice=True,
                reason=f"Your selected {pref_label} is disconnected or unavailable.",
            )

        non_virtual = [c for c in available if c.category != "virtual"] or available
        chosen = non_virtual[0]
        return CameraSelectionResult(
            camera=chosen,
            source="auto_fallback",
            requires_user_notice=True,
            reason=f"Selected {pref_label} is unavailable; switched to '{chosen.name}'.",
        )

    # No explicit selection: prefer built-in or non-virtual primary camera
    non_virtual = [c for c in available if c.category != "virtual"] or available
    builtin = next((c for c in non_virtual if c.category == "builtin"), None)
    chosen = builtin or non_virtual[0]
    return CameraSelectionResult(camera=chosen, source="default")


def windows_get_displays() -> List[Dict[str, Any]]:
    """Enumerate Windows physical monitors with bounds and DPI scaling factor via Win32 ctypes."""
    if sys.platform != "win32":
        return []
    displays: List[Dict[str, Any]] = []
    try:
        import ctypes
        from ctypes import wintypes

        class MONITORINFOEXW(ctypes.Structure):
            _fields_ = [
                ("cbSize", wintypes.DWORD),
                ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT),
                ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32),
            ]

        user32 = ctypes.windll.user32
        MONITORENUMPROC = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )

        shcore = getattr(ctypes.windll, "shcore", None)

        def _cb(hmon, _hdc, _lprect, _lparam):
            mi = MONITORINFOEXW()
            mi.cbSize = ctypes.sizeof(MONITORINFOEXW)
            if user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                scale = 1.0
                if shcore is not None and hasattr(shcore, "GetDpiForMonitor"):
                    dx = ctypes.c_uint(96)
                    dy = ctypes.c_uint(96)
                    try:
                        if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0:
                            scale = round(max(1.0, float(dx.value) / 96.0), 2)
                    except Exception:
                        pass
                r = mi.rcMonitor
                idx = len(displays)
                displays.append(
                    {
                        "display_id": int(hmon) or (idx + 1),
                        "device_name": str(mi.szDevice or f"DISPLAY{idx + 1}"),
                        "x": float(r.left),
                        "y": float(r.top),
                        "width": float(max(0, r.right - r.left)),
                        "height": float(max(0, r.bottom - r.top)),
                        "scale_factor": scale,
                        "is_main": bool(mi.dwFlags & 0x00000001),
                    }
                )
            return True

        user32.EnumDisplayMonitors(0, 0, MONITORENUMPROC(_cb), 0)
    except Exception as exc:
        logger.debug("Windows display enumeration failed: %s", exc)
    return displays


def linux_get_displays() -> List[Dict[str, Any]]:
    """Lightweight non-crashing display descriptor on Linux X11/Wayland."""
    ds, de = detect_linux_session_metadata()
    return [
        {
            "display_id": 1,
            "device_name": f"{ds or 'display'}-primary",
            "x": 0.0,
            "y": 0.0,
            "width": 1920.0,
            "height": 1080.0,
            "scale_factor": 1.0,
            "is_main": True,
            "display_server": ds,
            "desktop_environment": de,
        }
    ] if shutil.which("xrandr") or ds in ("x11", "wayland") else []
