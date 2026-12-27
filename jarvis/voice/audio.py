"""Low-latency local audio capture and interruptible playback via PortAudio/sounddevice."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import queue as thread_queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple, Union

import numpy as np

from jarvis.platform.audio_backend import (
    check_audio_permission_status,
    enumerate_portaudio_devices,
    get_microphone_coordinator,
    prepare_pcm_for_asr,
    resolve_preferred_audio_device,
)
from jarvis.platform.detection import detect_platform_info
from jarvis.voice.analyzer import AudioAnalysisFrame, RealtimeAudioAnalyzer

logger = logging.getLogger("jarvis.voice.audio")


class AudioDeviceError(RuntimeError):
    """Raised when no usable audio input/output device is available."""


class MicrophonePermissionError(AudioDeviceError):
    """Raised when the OS denies or blocks microphone access."""


class MicrophoneDisconnectedError(AudioDeviceError):
    """Raised when a selected or active microphone disconnects mid-session."""


class MicrophoneBusyError(AudioDeviceError):
    """Raised when another component already owns the active microphone stream."""


def _permission_remediation_hint() -> str:
    fam = detect_platform_info().os_family
    if fam == "windows":
        return "Grant access in Windows Settings > Privacy & security > Microphone (ms-settings:privacy-microphone)."
    if fam == "macos":
        return "Grant permission in macOS System Settings > Privacy & Security > Microphone."
    return "Verify PulseAudio/PipeWire or ALSA microphone permissions for your user session."


@dataclass
class AudioDeviceStatus:
    """Summary of available local audio input/output devices."""

    has_input: bool
    has_output: bool
    input_name: Optional[str] = None
    output_name: Optional[str] = None
    error: Optional[str] = None
    selection_source: str = "system_default"
    fallback_notice: Optional[str] = None
    host_api: Optional[str] = None
    permission_granted: bool = True
    permission_status: str = "unknown"
    permission_settings_url: Optional[str] = None


def check_audio_devices(
    mic_device: Optional[Union[int, str]] = None,
    output_device: Optional[Union[int, str]] = None,
    *,
    auto_fallback: bool = False,
) -> AudioDeviceStatus:
    """Inspect local audio input/output availability via PortAudio with host-API & fallback awareness."""
    perm = check_audio_permission_status()
    try:
        import sounddevice as sd
    except Exception as exc:
        return AudioDeviceStatus(
            has_input=False,
            has_output=False,
            error=f"sounddevice/PortAudio unavailable: {exc}",
            permission_granted=bool(perm.get("granted", True)),
            permission_status=str(perm.get("status", "unknown")),
            permission_settings_url=perm.get("settings_url"),
        )

    input_name: Optional[str] = None
    output_name: Optional[str] = None
    has_input = False
    has_output = False
    selection_source = "system_default"
    host_api: Optional[str] = None
    notices = []
    errors = []

    all_devs = enumerate_portaudio_devices(sd_module=sd)
    if all_devs:
        in_res = resolve_preferred_audio_device(
            [d for d in all_devs if d.kind == "input"],
            kind="input",
            preferred=mic_device,
            auto_fallback=auto_fallback,
        )
        if in_res.device is not None:
            has_input = True
            input_name = in_res.device.name
            selection_source = in_res.source
            host_api = in_res.device.host_api or host_api
            if in_res.requires_user_notice and in_res.reason:
                notices.append(in_res.reason)
        elif in_res.reason:
            errors.append(in_res.reason)

        out_res = resolve_preferred_audio_device(
            [d for d in all_devs if d.kind == "output"],
            kind="output",
            preferred=output_device,
            auto_fallback=auto_fallback,
        )
        if out_res.device is not None:
            has_output = True
            output_name = out_res.device.name
            if not host_api and out_res.device.host_api:
                host_api = out_res.device.host_api
            if out_res.requires_user_notice and out_res.reason:
                notices.append(out_res.reason)
        elif out_res.reason:
            errors.append(out_res.reason)
    else:
        try:
            in_info = sd.query_devices(device=mic_device, kind="input")
            if in_info and int(in_info.get("max_input_channels", 0)) > 0:
                has_input = True
                input_name = str(in_info.get("name", "Default Input"))
        except Exception as exc:
            errors.append(f"Input device check failed: {exc}")

        try:
            out_info = sd.query_devices(device=output_device, kind="output")
            if out_info and int(out_info.get("max_output_channels", 0)) > 0:
                has_output = True
                output_name = str(out_info.get("name", "Default Output"))
        except Exception as exc:
            errors.append(f"Output device check failed: {exc}")

    return AudioDeviceStatus(
        has_input=has_input,
        has_output=has_output,
        input_name=input_name,
        output_name=output_name,
        error="; ".join(errors) if errors else None,
        selection_source=selection_source,
        fallback_notice=" ".join(notices) if notices else None,
        host_api=host_api,
        permission_granted=bool(perm.get("granted", True)),
        permission_status=str(perm.get("status", "unknown")),
        permission_settings_url=perm.get("settings_url"),
    )


class MicrophoneStream:
    """Async 16 kHz mono float32 microphone stream with bounded frame queue & exclusive coordination."""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_samples: int = 512,
        device: Optional[Union[int, str]] = None,
        max_queue_frames: int = 200,
        auto_fallback: bool = False,
        owner_id: str = "voice_pipeline",
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.device = device
        self.max_queue_frames = max_queue_frames
        self.auto_fallback = auto_fallback
        self.owner_id = owner_id
        self._queue: Optional[asyncio.Queue] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stream = None
        self._running = False
        self._device_sample_rate: int = sample_rate
        self.resolved_device_index: Optional[int] = None
        self.resolved_device_name: Optional[str] = None
        self.resolved_device_id: Optional[str] = None
        self.last_selection_notice: Optional[str] = None

    def _downsample_to_target(self, chunk: np.ndarray) -> np.ndarray:
        return prepare_pcm_for_asr(
            chunk,
            src_sample_rate=self._device_sample_rate,
            target_sample_rate=self.sample_rate,
            clip_peak=False,
        )

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.debug("Microphone stream status: %s", status)
        if not self._running or self._queue is None or self._loop is None:
            return
        raw = indata.copy()
        chunk = self._downsample_to_target(raw)

        def _enqueue() -> None:
            if self._queue is None:
                return
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                self._queue.put_nowait(chunk)
            except asyncio.QueueFull:
                pass

        self._loop.call_soon_threadsafe(_enqueue)

    async def start(self) -> None:
        """Open and start the microphone capture stream cleanly under shared ownership."""
        if self._running:
            return

        coordinator = get_microphone_coordinator()
        ok, busy_reason = coordinator.acquire(self.owner_id)
        if not ok:
            raise MicrophoneBusyError(busy_reason or "Microphone capture is already active.")

        try:
            import sounddevice as sd
        except Exception as exc:
            coordinator.release(self.owner_id)
            raise AudioDeviceError(f"sounddevice unavailable: {exc}") from exc

        perm = check_audio_permission_status()
        if perm.get("status") == "denied":
            coordinator.release(self.owner_id)
            raise MicrophonePermissionError(f"Microphone access denied. {_permission_remediation_hint()}")

        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=self.max_queue_frames)
        self._running = True
        self.last_selection_notice = None

        def _open_stream() -> None:
            devices = enumerate_portaudio_devices(kind="input", sd_module=sd)
            open_device: Optional[Union[int, str]] = self.device
            if devices:
                sel = resolve_preferred_audio_device(
                    devices,
                    kind="input",
                    preferred=self.device,
                    auto_fallback=self.auto_fallback,
                )
                if sel.device is None:
                    raise MicrophoneDisconnectedError(
                        sel.reason or "No usable microphone device is currently available."
                    )
                open_device = sel.device.index
                self.resolved_device_index = sel.device.index
                self.resolved_device_name = sel.device.name
                self.resolved_device_id = sel.device.device_id
                if sel.requires_user_notice and sel.reason:
                    self.last_selection_notice = sel.reason
                native_sr = int(sel.device.default_samplerate or self.sample_rate)
            else:
                in_info = sd.query_devices(device=self.device, kind="input")
                native_sr = int(round(float(in_info.get("default_samplerate", self.sample_rate))))
                self.resolved_device_name = str(in_info.get("name", "Default Input"))

            self._device_sample_rate = native_sr if native_sr >= self.sample_rate else self.sample_rate
            device_blocksize = max(
                self.chunk_samples,
                int(round(self.chunk_samples * (self._device_sample_rate / float(self.sample_rate)))),
            )
            stream = sd.InputStream(
                samplerate=self._device_sample_rate,
                channels=1,
                dtype="float32",
                blocksize=device_blocksize,
                device=open_device,
                callback=self._callback,
            )
            stream.start()
            self._stream = stream

        try:
            await asyncio.to_thread(_open_stream)
        except MicrophoneDisconnectedError:
            self._running = False
            self._stream = None
            coordinator.release(self.owner_id)
            raise
        except Exception as exc:
            self._running = False
            self._stream = None
            coordinator.release(self.owner_id)
            msg = str(exc)
            low = msg.lower()
            if "permission" in low or "denied" in low or "not authorized" in low:
                raise MicrophonePermissionError(f"Microphone access denied. {_permission_remediation_hint()}") from exc
            if "unavail" in low or "invalid device" in low or "unplugged" in low or "no device" in low:
                raise MicrophoneDisconnectedError(
                    f"Microphone device is unavailable or disconnected: {msg}"
                ) from exc
            raise AudioDeviceError(
                f"Failed to open microphone stream: {msg}. {_permission_remediation_hint()}"
            ) from exc

    async def read_frame(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Read the next audio frame, or return None on timeout."""
        if not self._running or self._queue is None:
            return None
        try:
            return await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except asyncio.TimeoutError:
            return None

    def flush(self) -> None:
        """Discard any queued microphone frames (e.g., after speaker playback)."""
        if self._queue is None:
            return
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def stop(self) -> None:
        """Close and release the microphone stream and coordinator lock without blocking the event loop."""
        self._running = False
        stream = self._stream
        self._stream = None
        try:
            if stream is not None:
                def _close_stream() -> None:
                    try:
                        stream.stop()
                        stream.close()
                    except Exception as exc:
                        logger.debug("Error closing microphone stream: %s", exc)

                await asyncio.to_thread(_close_stream)
            self.flush()
        finally:
            get_microphone_coordinator().release(self.owner_id)


def trim_silence(
    samples: np.ndarray,
    threshold: float = 0.004,
    pad_samples: int = 1200,
) -> np.ndarray:
    """Trim excessive leading/trailing silence while keeping a natural ~50 ms pause."""
    if samples.size == 0:
        return samples
    active = np.flatnonzero(np.abs(samples) > threshold)
    if active.size == 0:
        return np.zeros(0, dtype=np.float32)
    start = max(0, int(active[0]) - pad_samples // 2)
    end = min(samples.shape[0], int(active[-1]) + 1 + pad_samples)
    return samples[start:end]


def compute_normalized_level(
    samples: np.ndarray,
    *,
    noise_floor_db: float = -52.0,
    ceiling_db: float = -12.0,
) -> Tuple[float, float]:
    """Compute silence-gated normalized dBFS level and spectral brightness in [0, 1].

    Never retains or exposes raw PCM samples.
    """
    if samples.size == 0:
        return 0.0, 0.0
    arr = np.asarray(samples, dtype=np.float32).ravel()
    mean_sq = float(np.mean(arr * arr))
    if not math.isfinite(mean_sq) or mean_sq <= 1e-14:
        return 0.0, 0.0
    rms = math.sqrt(mean_sq)
    db = 20.0 * math.log10(max(rms, 1e-7))
    if db <= noise_floor_db:
        return 0.0, 0.0
    span = max(1.0, ceiling_db - noise_floor_db)
    level = max(0.0, min(1.0, (db - noise_floor_db) / span))
    brightness = 0.0
    if arr.size >= 4:
        diff = np.diff(arr)
        hf_sq = float(np.mean(diff * diff))
        brightness = max(0.0, min(1.0, hf_sq / (2.5 * mean_sq + 1e-9)))
    return level, brightness


class InterruptibleAudioPlayer:
    """Plays synthesized speech buffers with sub-30 ms interruption support."""

    def __init__(
        self,
        output_device: Optional[Union[int, str]] = None,
        on_playback_level: Optional[Callable[[float, float], None]] = None,
        on_playback_metrics: Optional[Callable[[AudioAnalysisFrame, float], None]] = None,
        profile_key: str = "jarvis",
        auto_fallback: bool = False,
    ) -> None:
        self.output_device = output_device
        self.auto_fallback = auto_fallback
        self.last_output_notice: Optional[str] = None
        self.on_playback_level = on_playback_level
        self.on_playback_metrics = on_playback_metrics
        self.profile_key = profile_key
        self._tts_analyzer = RealtimeAudioAnalyzer(
            base_noise_floor_db=-52.0,
            default_ceiling_db=-12.0,
            attack_tau_s=0.024,
            release_tau_s=0.135,
            band_release_tau_s=0.115,
            delta_release_tau_s=0.080,
        )
        self._stop_event = threading.Event()
        self._playing = False
        self._last_stopped_at: float = 0.0

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def last_stopped_at(self) -> float:
        return self._last_stopped_at

    def reset_analyzer(self) -> None:
        """Clear smoothed TTS audio analyzer envelopes immediately."""
        self._tts_analyzer.reset()

    def _emit_playback_zero(self) -> None:
        self._tts_analyzer.reset(self.profile_key)
        if self.on_playback_metrics is not None:
            try:
                self.on_playback_metrics(
                    AudioAnalysisFrame(
                        source="tts",
                        profile_key=self.profile_key,
                        timestamp=time.monotonic(),
                    ),
                    0.0,
                )
            except Exception:
                pass
        if self.on_playback_level is not None:
            try:
                self.on_playback_level(0.0, 0.0)
            except Exception:
                pass

    def _emit_playback_chunk(self, chunk: np.ndarray, sample_rate: int, stream_latency: float) -> None:
        if self.on_playback_metrics is None and self.on_playback_level is None:
            return
        frame = self._tts_analyzer.analyze_frame(
            chunk,
            sample_rate,
            source="tts",
            profile_key=self.profile_key,
        )
        if self.on_playback_metrics is not None:
            try:
                self.on_playback_metrics(frame, stream_latency)
            except Exception:
                pass
        if self.on_playback_level is not None:
            try:
                self.on_playback_level(frame.rms, frame.brightness)
            except Exception:
                pass

    def stop(self) -> None:
        """Immediately abort active audio playback."""
        self._stop_event.set()
        self._emit_playback_zero()

    def reset(self) -> None:
        """Clear stop signal before starting a new response."""
        self._stop_event.clear()
        self._tts_analyzer.reset()

    def _resample_for_output(
        self,
        samples: np.ndarray,
        src_sr: int,
        dst_sr: int,
    ) -> np.ndarray:
        if src_sr == dst_sr or samples.size == 0:
            return samples.astype(np.float32)
        target_len = max(1, int(round(samples.shape[0] * (dst_sr / float(src_sr)))))
        x_old = np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32)

    def _query_output_samplerate(self, fallback_sr: int) -> int:
        try:
            import sounddevice as sd

            info = sd.query_devices(device=self.output_device, kind="output")
            native = int(round(float(info.get("default_samplerate", fallback_sr))))
            return native if native > 0 else fallback_sr
        except Exception:
            return fallback_sr

    def _resolve_target_output_device(self, sd) -> Optional[Union[int, str]]:
        self.last_output_notice = None
        devices = enumerate_portaudio_devices(kind="output", sd_module=sd)
        if not devices:
            return self.output_device
        sel = resolve_preferred_audio_device(
            devices,
            kind="output",
            preferred=self.output_device,
            auto_fallback=self.auto_fallback,
        )
        if sel.device is None:
            raise AudioDeviceError(sel.reason or "Selected audio output device is unavailable.")
        if sel.requires_user_notice and sel.reason:
            self.last_output_notice = sel.reason
        return sel.device.index

    def _open_output_stream_resilient(
        self,
        sd,
        fallback_sr: int,
    ) -> Tuple[object, int]:
        """Open a PortAudio OutputStream, refreshing session on transient backend errors without silent speaker leakage."""
        target_dev = self._resolve_target_output_device(sd)
        out_sr = self._query_output_samplerate(fallback_sr) if target_dev == self.output_device else fallback_sr
        if target_dev is not None and target_dev != self.output_device:
            try:
                info = sd.query_devices(device=target_dev, kind="output")
                out_sr = int(round(float(info.get("default_samplerate", fallback_sr)))) or fallback_sr
            except Exception:
                pass
        block_frames = max(256, int(out_sr * 0.025))
        try:
            stream = sd.OutputStream(
                samplerate=out_sr,
                channels=1,
                dtype="float32",
                device=target_dev,
                blocksize=block_frames,
            )
            return stream, out_sr
        except Exception as first_exc:
            logger.warning("PortAudio OutputStream failed (%s); refreshing audio session and retrying...", first_exc)
            try:
                if hasattr(sd, "_terminate") and hasattr(sd, "_initialize"):
                    sd._terminate()
                    sd._initialize()
            except Exception:
                pass
            retry_devs: Tuple[Optional[Union[int, str]], ...] = (
                (target_dev, None) if (self.output_device is None or self.auto_fallback) else (target_dev,)
            )
            for dev in retry_devs:
                try:
                    info = sd.query_devices(device=dev, kind="output")
                    native = int(round(float(info.get("default_samplerate", fallback_sr))))
                    retry_sr = native if native > 0 else fallback_sr
                    retry_block = max(256, int(retry_sr * 0.025))
                    stream = sd.OutputStream(
                        samplerate=retry_sr,
                        channels=1,
                        dtype="float32",
                        device=dev,
                        blocksize=retry_block,
                    )
                    return stream, retry_sr
                except Exception:
                    continue
            raise first_exc

    def _play_via_platform_fallback(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        meta: Any = None,
        on_chunk_progress: Optional[Callable[[Any, float], None]] = None,
    ) -> bool:
        """Cross-platform native playback fallback (`afplay` on macOS, `winsound` on Windows, Linux CLI)."""
        if self.output_device is not None and not self.auto_fallback:
            raise AudioDeviceError(
                f"Selected audio output ('{self.output_device}') is unavailable via PortAudio."
            )
        if sys.platform == "darwin":
            return self._play_via_afplay(samples, sample_rate, meta=meta, on_chunk_progress=on_chunk_progress)
        if sys.platform == "win32":
            return self._play_via_winsound(samples, sample_rate, meta=meta, on_chunk_progress=on_chunk_progress)
        return self._play_via_linux_cli(samples, sample_rate, meta=meta, on_chunk_progress=on_chunk_progress)

    def _play_via_winsound(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        meta: Any = None,
        on_chunk_progress: Optional[Callable[[Any, float], None]] = None,
    ) -> bool:
        import winsound  # type: ignore

        arr = np.asarray(samples, dtype=np.float32).flatten()
        if arr.size == 0 or self._stop_event.is_set():
            return not self._stop_event.is_set()
        pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        fd, tmp_wav = tempfile.mkstemp(prefix="jarvis_play_", suffix=".wav")
        os.close(fd)
        try:
            with wave.open(tmp_wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm16.tobytes())
            winsound.PlaySound(tmp_wav, winsound.SND_FILENAME | winsound.SND_ASYNC)
            duration_s = max(0.05, float(arr.size) / max(1, int(sample_rate)))
            started_at = time.monotonic()
            chunk_samples = max(256, int(sample_rate * 0.04))
            idx = 0
            while (time.monotonic() - started_at) < duration_s:
                if self._stop_event.is_set():
                    winsound.PlaySound(None, 0)
                    return False
                if idx < arr.size:
                    end = min(arr.size, idx + chunk_samples)
                    self._emit_playback_chunk(arr[idx:end], int(sample_rate), 0.02)
                    idx = end
                if meta is not None and on_chunk_progress is not None:
                    try:
                        on_chunk_progress(meta, min(0.95, (time.monotonic() - started_at) / duration_s))
                    except Exception:
                        pass
                time.sleep(0.04)
            if meta is not None and on_chunk_progress is not None and not self._stop_event.is_set():
                try:
                    on_chunk_progress(meta, 1.0)
                except Exception:
                    pass
            return not self._stop_event.is_set()
        finally:
            try:
                winsound.PlaySound(None, 0)
            except Exception:
                pass
            if os.path.exists(tmp_wav):
                try:
                    os.unlink(tmp_wav)
                except Exception:
                    pass

    def _play_via_linux_cli(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        meta: Any = None,
        on_chunk_progress: Optional[Callable[[Any, float], None]] = None,
    ) -> bool:
        player_bin = shutil.which("pw-play") or shutil.which("paplay") or shutil.which("aplay")
        if not player_bin:
            raise AudioDeviceError("PortAudio failed and no Linux fallback audio player (pw-play/paplay/aplay) found.")
        arr = np.asarray(samples, dtype=np.float32).flatten()
        if arr.size == 0 or self._stop_event.is_set():
            return not self._stop_event.is_set()
        pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        fd, tmp_wav = tempfile.mkstemp(prefix="jarvis_play_", suffix=".wav")
        os.close(fd)
        proc = None
        try:
            with wave.open(tmp_wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm16.tobytes())
            proc = subprocess.Popen([player_bin, tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            while proc.poll() is None:
                if self._stop_event.is_set():
                    proc.terminate()
                    return False
                time.sleep(0.04)
            ok = proc.returncode == 0
            if ok and meta is not None and on_chunk_progress is not None:
                try:
                    on_chunk_progress(meta, 1.0)
                except Exception:
                    pass
            return ok
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
            if os.path.exists(tmp_wav):
                try:
                    os.unlink(tmp_wav)
                except Exception:
                    pass

    def _play_via_afplay(
        self,
        samples: np.ndarray,
        sample_rate: int,
        *,
        meta: Any = None,
        on_chunk_progress: Optional[Callable[[Any, float], None]] = None,
    ) -> bool:
        """Fallback macOS playback using `/usr/bin/afplay` if PortAudio HAL refuses OutputStream."""
        afplay = shutil.which("afplay")
        if not afplay:
            raise AudioDeviceError("PortAudio failed and macOS `afplay` is unavailable.")
        arr = np.asarray(samples, dtype=np.float32).flatten()
        if arr.size == 0 or self._stop_event.is_set():
            return not self._stop_event.is_set()
        pcm16 = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        fd, tmp_wav = tempfile.mkstemp(prefix="jarvis_play_", suffix=".wav")
        os.close(fd)
        proc = None
        try:
            with wave.open(tmp_wav, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm16.tobytes())
            proc = subprocess.Popen([afplay, tmp_wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            duration_s = max(0.05, float(arr.size) / max(1, int(sample_rate)))
            started_at = time.monotonic()
            if meta is not None and on_chunk_progress is not None:
                try:
                    on_chunk_progress(meta, 0.0)
                except Exception:
                    pass
            chunk_samples = max(256, int(sample_rate * 0.04))
            idx = 0
            while proc.poll() is None:
                if self._stop_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.0)
                    except Exception:
                        proc.kill()
                    return False
                if idx < arr.size:
                    end = min(arr.size, idx + chunk_samples)
                    self._emit_playback_chunk(arr[idx:end], int(sample_rate), 0.02)
                    idx = end
                if meta is not None and on_chunk_progress is not None:
                    try:
                        frac = min(0.95, (time.monotonic() - started_at) / duration_s)
                        on_chunk_progress(meta, frac)
                    except Exception:
                        pass
                time.sleep(0.04)
            ok = proc.returncode == 0
            if ok and meta is not None and on_chunk_progress is not None and not self._stop_event.is_set():
                try:
                    on_chunk_progress(meta, 1.0)
                except Exception:
                    pass
            return ok
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
            if os.path.exists(tmp_wav):
                try:
                    os.unlink(tmp_wav)
                except Exception:
                    pass

    def _play_blocking(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Play float32 samples synchronously in chunks; returns False if interrupted."""
        if samples.size == 0 or self._stop_event.is_set():
            return not self._stop_event.is_set()

        import sounddevice as sd

        self._playing = True
        self._tts_analyzer.reset(self.profile_key)
        try:
            try:
                stream, out_sr = self._open_output_stream_resilient(sd, sample_rate)
            except Exception as exc:
                logger.warning("PortAudio unavailable for OutputStream (%s); using platform playback fallback.", exc)
                return self._play_via_platform_fallback(samples, sample_rate)

            resampled = self._resample_for_output(samples, sample_rate, out_sr)
            audio = np.asarray(resampled, dtype=np.float32).reshape(-1, 1)
            block_frames = max(256, int(out_sr * 0.025))  # ~25 ms blocks
            idx = 0
            total = audio.shape[0]
            with stream:
                try:
                    stream_latency = max(0.0, min(0.16, float(getattr(stream, "latency", 0.0) or 0.0)))
                except (TypeError, ValueError):
                    stream_latency = 0.0
                while idx < total:
                    if self._stop_event.is_set():
                        return False
                    end = min(total, idx + block_frames)
                    self._emit_playback_chunk(audio[idx:end, 0], out_sr, stream_latency)
                    stream.write(audio[idx:end])
                    idx = end
            return True
        finally:
            self._playing = False
            self._last_stopped_at = time.monotonic()
            self._emit_playback_zero()

    async def play(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Play audio asynchronously; returns True if completed, False if interrupted."""
        if self._stop_event.is_set():
            return False
        return await asyncio.to_thread(self._play_blocking, samples, sample_rate)

    def _play_queue_blocking(
        self,
        sync_queue: "thread_queue.Queue[Any]",
        on_chunk_progress: Optional[Callable[[Any, float], None]] = None,
    ) -> bool:
        """Play a sequence of audio buffers through one continuous OutputStream."""
        import sounddevice as sd

        stream = None
        out_sr: Optional[int] = None
        stream_latency = 0.0
        self._playing = True
        self._tts_analyzer.reset(self.profile_key)
        try:
            while not self._stop_event.is_set():
                try:
                    item = sync_queue.get(timeout=0.05)
                except thread_queue.Empty:
                    continue

                if item is None:
                    return True

                if isinstance(item, tuple) and len(item) == 3:
                    samples, sample_rate, meta = item
                else:
                    samples, sample_rate = item
                    meta = None
                if samples.size == 0:
                    if meta is not None and on_chunk_progress is not None:
                        try:
                            on_chunk_progress(meta, 1.0)
                        except Exception:
                            pass
                    continue

                if stream is None or out_sr is None:
                    try:
                        stream, out_sr = self._open_output_stream_resilient(sd, sample_rate)
                        stream.start()
                        try:
                            stream_latency = max(0.0, min(0.16, float(getattr(stream, "latency", 0.0) or 0.0)))
                        except (TypeError, ValueError):
                            stream_latency = 0.0
                    except Exception as exc:
                        logger.warning("Continuous OutputStream unavailable (%s); falling back to platform player.", exc)
                        if not self._play_via_platform_fallback(
                            samples,
                            sample_rate,
                            meta=meta,
                            on_chunk_progress=on_chunk_progress,
                        ):
                            return False
                        continue

                resampled = self._resample_for_output(samples, sample_rate, out_sr)
                audio = np.asarray(resampled, dtype=np.float32).reshape(-1, 1)
                block_frames = max(256, int(out_sr * 0.025))
                idx = 0
                total = max(1, audio.shape[0])
                if meta is not None and on_chunk_progress is not None:
                    try:
                        on_chunk_progress(meta, 0.0)
                    except Exception:
                        pass
                while idx < audio.shape[0]:
                    if self._stop_event.is_set():
                        return False
                    end = min(audio.shape[0], idx + block_frames)
                    self._emit_playback_chunk(audio[idx:end, 0], out_sr, stream_latency)
                    if meta is not None and on_chunk_progress is not None:
                        try:
                            on_chunk_progress(meta, min(1.0, end / float(total)))
                        except Exception:
                            pass
                    stream.write(audio[idx:end])
                    idx = end
                if meta is not None and on_chunk_progress is not None and not self._stop_event.is_set():
                    try:
                        on_chunk_progress(meta, 1.0)
                    except Exception:
                        pass
            return False
        finally:
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            self._playing = False
            self._last_stopped_at = time.monotonic()
            self._emit_playback_zero()

    async def play_stream(
        self,
        sync_queue: "thread_queue.Queue[Any]",
        on_chunk_progress: Optional[Callable[[Any, float], None]] = None,
    ) -> bool:
        """Play prefetched audio chunks continuously with zero inter-sentence stream gaps."""
        if self._stop_event.is_set():
            return False
        return await asyncio.to_thread(self._play_queue_blocking, sync_queue, on_chunk_progress)
