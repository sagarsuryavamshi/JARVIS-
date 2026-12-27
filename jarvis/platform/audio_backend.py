"""Cross-platform audio device discovery, stable selection, permissions, and ASR/TTS preprocessing (Phase 12.4)."""

from __future__ import annotations

import logging
import platform as _platform
import re
import sys
import threading
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger("jarvis.platform.audio")

AudioKind = Literal["input", "output"]
DeviceCategory = Literal["builtin", "bluetooth", "usb", "wired", "external", "virtual", "unknown"]


@dataclass(frozen=True)
class AudioDeviceDescriptor:
    """Stable cross-platform audio endpoint metadata."""

    index: int
    device_id: str
    name: str
    kind: AudioKind
    host_api: str = ""
    max_channels: int = 1
    default_samplerate: int = 16000
    is_default: bool = False
    device_category: DeviceCategory = "unknown"
    available: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DeviceSelectionResult:
    """Result of resolving a microphone or speaker according to explicit priority & fallback policy."""

    device: Optional[AudioDeviceDescriptor]
    source: Literal["user_selected", "system_default", "auto_fallback", "unavailable"]
    requires_user_notice: bool = False
    reason: str = ""


def _classify_device_category(name: str) -> DeviceCategory:
    low = (name or "").lower()
    if any(k in low for k in ("airpods", "bluetooth", "hands-free", "handsfree", "bt ", "wh-1000", "buds", "bose qc", "jabra")):
        return "bluetooth"
    if any(k in low for k in ("usb", "yeti", "shure", "rode", "focusrite", "scarlett", "behringer", "audio-technica")):
        return "usb"
    if any(k in low for k in ("blackhole", "virtual", "loopback", "vb-audio", "soundflower")):
        return "virtual"
    if any(k in low for k in ("headset", "headphone", "earphone", "earpiece", "3.5mm", "analog")):
        return "wired"
    if any(k in low for k in ("built-in", "internal", "macbook", "realtek", "high definition audio", "intel", "conexant", "array")):
        return "builtin"
    if any(k in low for k in ("hdmi", "displayport", "monitor", "external", "speaker", "dock")):
        return "external"
    return "unknown"


def _normalize_device_name(name: str) -> str:
    return re.sub(r"\s+", " ", (name or "").strip()).lower()


def make_stable_device_id(kind: AudioKind, name: str, channels: int = 1) -> str:
    norm = re.sub(r"[^a-z0-9]+", "_", _normalize_device_name(name)).strip("_") or "device"
    return f"{kind}:{norm}:{max(1, int(channels))}"


def preferred_host_api_order(os_family: Optional[str] = None) -> Tuple[str, ...]:
    fam = os_family
    if fam is None:
        sys_n = _platform.system().lower()
        fam = "macos" if sys_n == "darwin" else ("windows" if sys_n == "windows" else "linux")
    if fam == "windows":
        return ("windows wasapi", "windows wdm-ks", "windows directsound", "mme")
    if fam == "macos":
        return ("core audio",)
    return ("pipewire", "pulse", "alsa", "jack")


def _host_api_rank(host_api: str, os_family: Optional[str] = None) -> int:
    low = (host_api or "").lower()
    for idx, pref in enumerate(preferred_host_api_order(os_family)):
        if pref in low:
            return idx
    return 99


def enumerate_portaudio_devices(
    *,
    kind: Optional[AudioKind] = None,
    sd_module: Any = None,
) -> List[AudioDeviceDescriptor]:
    """Enumerate available audio input/output devices via sounddevice/PortAudio safely."""
    try:
        sd = sd_module
        if sd is None:
            import sounddevice as sd  # type: ignore
    except Exception:
        return []

    try:
        devs = sd.query_devices()
        hostapis = sd.query_hostapis()
        default_pair = getattr(sd.default, "device", (None, None))
        default_in_idx = default_pair[0] if isinstance(default_pair, (list, tuple)) and len(default_pair) >= 1 else None
        default_out_idx = default_pair[1] if isinstance(default_pair, (list, tuple)) and len(default_pair) >= 2 else None
    except Exception:
        return []

    results: List[AudioDeviceDescriptor] = []
    for idx, d in enumerate(devs):
        name = str(d.get("name", f"Device {idx}")).strip()
        ha_idx = int(d.get("hostapi", 0) or 0)
        ha_name = ""
        if isinstance(hostapis, (list, tuple)) and 0 <= ha_idx < len(hostapis):
            ha_name = str(hostapis[ha_idx].get("name", ""))
        sr = int(round(float(d.get("default_samplerate", 16000) or 16000)))
        cat = _classify_device_category(name)

        in_ch = int(d.get("max_input_channels", 0) or 0)
        if in_ch > 0 and kind in (None, "input"):
            results.append(
                AudioDeviceDescriptor(
                    index=idx,
                    device_id=make_stable_device_id("input", name, in_ch),
                    name=name,
                    kind="input",
                    host_api=ha_name,
                    max_channels=in_ch,
                    default_samplerate=sr,
                    is_default=(idx == default_in_idx),
                    device_category=cat,
                )
            )
        out_ch = int(d.get("max_output_channels", 0) or 0)
        if out_ch > 0 and kind in (None, "output"):
            results.append(
                AudioDeviceDescriptor(
                    index=idx,
                    device_id=make_stable_device_id("output", name, out_ch),
                    name=name,
                    kind="output",
                    host_api=ha_name,
                    max_channels=out_ch,
                    default_samplerate=sr,
                    is_default=(idx == default_out_idx),
                    device_category=cat,
                )
            )
    return results


def resolve_preferred_audio_device(
    devices: Sequence[AudioDeviceDescriptor],
    *,
    kind: AudioKind,
    preferred: Optional[Union[int, str]] = None,
    auto_fallback: bool = False,
    os_family: Optional[str] = None,
) -> DeviceSelectionResult:
    """Resolve input/output device cleanly without blindly choosing devices[0].

    Priority:
      1. User-selected device (`preferred` matches `device_id`, exact name, or int index cleanly,
         breaking duplicate host-API ties in favor of WASAPI on Windows / Core Audio on macOS).
      2. System default device when `preferred` is unset/None/"".
      3. Only when `auto_fallback=True`, pick a compatible non-virtual alternative.
    """
    candidates = [d for d in devices if d.kind == kind and d.available and d.max_channels > 0]
    if not candidates:
        return DeviceSelectionResult(
            device=None,
            source="unavailable",
            requires_user_notice=True,
            reason=f"No {kind} audio device is currently available.",
        )

    def _pick_best_hostapi(matches: List[AudioDeviceDescriptor]) -> AudioDeviceDescriptor:
        matches.sort(key=lambda d: (_host_api_rank(d.host_api, os_family), 0 if d.is_default else 1, d.index))
        return matches[0]

    pref_str = str(preferred).strip() if preferred is not None else ""
    if pref_str:
        matches: List[AudioDeviceDescriptor] = []
        if isinstance(preferred, int) or (pref_str.isdigit()):
            want_idx = int(pref_str)
            matches = [d for d in candidates if d.index == want_idx]
        if not matches:
            matches = [d for d in candidates if d.device_id == pref_str]
        if not matches:
            norm_pref = _normalize_device_name(pref_str)
            matches = [d for d in candidates if _normalize_device_name(d.name) == norm_pref]
        if not matches:
            norm_pref = _normalize_device_name(pref_str)
            matches = [d for d in candidates if norm_pref in _normalize_device_name(d.name)]

        if matches:
            return DeviceSelectionResult(device=_pick_best_hostapi(matches), source="user_selected")

        # Selected device unplugged or unavailable! Do NOT silently activate another unless permitted.
        if not auto_fallback:
            return DeviceSelectionResult(
                device=None,
                source="unavailable",
                requires_user_notice=True,
                reason=f"Your selected {'microphone' if kind == 'input' else 'audio output'} ('{pref_str}') is unavailable.",
            )
        defaults = [d for d in candidates if d.is_default]
        if defaults:
            chosen = _pick_best_hostapi(defaults)
            return DeviceSelectionResult(
                device=chosen,
                source="auto_fallback",
                requires_user_notice=True,
                reason=f"Selected {'microphone' if kind == 'input' else 'speaker'} '{pref_str}' unavailable; using default '{chosen.name}'.",
            )
        non_virtual = [d for d in candidates if d.device_category != "virtual"] or candidates
        chosen = _pick_best_hostapi(non_virtual)
        return DeviceSelectionResult(
            device=chosen,
            source="auto_fallback",
            requires_user_notice=True,
            reason=f"Selected {'microphone' if kind == 'input' else 'speaker'} '{pref_str}' unavailable; using '{chosen.name}'.",
        )

    # No explicit user preference: use system default (never blindly pick first virtual/enumerated device)
    defaults = [d for d in candidates if d.is_default]
    if defaults:
        return DeviceSelectionResult(device=_pick_best_hostapi(defaults), source="system_default")

    non_virtual = [d for d in candidates if d.device_category != "virtual"]
    if auto_fallback and non_virtual:
        chosen = _pick_best_hostapi(non_virtual)
        return DeviceSelectionResult(device=chosen, source="auto_fallback")
    if len(non_virtual) == 1:
        return DeviceSelectionResult(device=non_virtual[0], source="system_default")

    return DeviceSelectionResult(
        device=None,
        source="unavailable",
        requires_user_notice=True,
        reason=f"No system default {kind} audio device is configured.",
    )


def prepare_pcm_for_asr(
    audio: np.ndarray,
    *,
    src_sample_rate: int = 16000,
    target_sample_rate: int = 16000,
    clip_peak: bool = True,
) -> np.ndarray:
    """Convert mono/stereo PCM float32 cleanly to target mono rate without repeated resampling or word clipping."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, 0] if arr.shape[1] == 1 else np.mean(arr, axis=1)
    else:
        arr = arr.ravel()
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    src_sr = max(1, int(src_sample_rate))
    dst_sr = max(1, int(target_sample_rate))
    if src_sr != dst_sr:
        if src_sr % dst_sr == 0:
            factor = src_sr // dst_sr
            usable = (arr.size // factor) * factor
            if usable > 0:
                arr = arr[:usable].reshape(-1, factor).mean(axis=1).astype(np.float32)
        else:
            target_len = max(1, int(round(arr.size * (dst_sr / float(src_sr)))))
            x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)

    if clip_peak and arr.size > 0:
        peak = float(np.max(np.abs(arr)))
        if peak > 1.0:
            arr = (arr / peak).astype(np.float32)
    return arr.astype(np.float32, copy=False)


class MicrophoneOwnerCoordinator:
    """Coordinates exclusive ownership of microphone capture across pipeline & UI mic test."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: Optional[str] = None

    @property
    def current_owner(self) -> Optional[str]:
        with self._lock:
            return self._owner

    def acquire(self, owner: str) -> Tuple[bool, Optional[str]]:
        with self._lock:
            if self._owner is not None and self._owner != owner:
                return False, f"Microphone stream already owned by '{self._owner}'."
            self._owner = owner
            return True, None

    def release(self, owner: str) -> None:
        with self._lock:
            if self._owner == owner:
                self._owner = None


def check_audio_permission_status(os_family: Optional[str] = None) -> Dict[str, Any]:
    """Return non-prompting microphone permission metadata across macOS, Windows, and Linux."""
    fam = os_family
    if fam is None:
        sys_n = _platform.system().lower()
        fam = "macos" if sys_n == "darwin" else ("windows" if sys_n == "windows" else "linux")

    if fam == "macos" and sys.platform == "darwin":
        try:
            import AVFoundation  # type: ignore

            code = int(AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeAudio))
            status = {0: "not_requested", 1: "restricted", 2: "denied", 3: "granted"}.get(code, "unknown")
            return {
                "status": status,
                "granted": status == "granted",
                "backend": "core_audio",
                "settings_url": "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
            }
        except Exception:
            pass

    if fam == "windows":
        if sys.platform == "win32":
            try:
                import winreg  # type: ignore

                key_path = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as k:
                    val, _ = winreg.QueryValueEx(k, "Value")
                    low = str(val or "").strip().lower()
                    granted = low == "allow"
                    status = "granted" if granted else ("denied" if low == "deny" else "unknown")
                    return {
                        "status": status,
                        "granted": granted,
                        "backend": "wasapi",
                        "settings_url": "ms-settings:privacy-microphone",
                    }
            except Exception:
                pass
        return {
            "status": "unknown",
            "granted": True,
            "backend": "wasapi",
            "settings_url": "ms-settings:privacy-microphone",
        }

    # Linux (PipeWire/Pulse/ALSA) does not gate microphone via a global OS TCC consent store
    return {
        "status": "granted",
        "granted": True,
        "backend": preferred_host_api_order(fam)[0],
        "settings_url": None,
    }


_DEFAULT_MIC_COORDINATOR = MicrophoneOwnerCoordinator()


def get_microphone_coordinator() -> MicrophoneOwnerCoordinator:
    return _DEFAULT_MIC_COORDINATOR
