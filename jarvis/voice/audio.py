"""Low-latency local audio capture and interruptible playback via PortAudio/sounddevice."""

from __future__ import annotations

import asyncio
import logging
import math
import queue as thread_queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import numpy as np

from jarvis.voice.analyzer import AudioAnalysisFrame, RealtimeAudioAnalyzer

logger = logging.getLogger("jarvis.voice.audio")


class AudioDeviceError(RuntimeError):
    """Raised when no usable audio input/output device is available."""


class MicrophonePermissionError(AudioDeviceError):
    """Raised when macOS denies or blocks microphone access."""


@dataclass
class AudioDeviceStatus:
    """Summary of available local audio input/output devices."""

    has_input: bool
    has_output: bool
    input_name: Optional[str] = None
    output_name: Optional[str] = None
    error: Optional[str] = None


def check_audio_devices(
    mic_device: Optional[Union[int, str]] = None,
    output_device: Optional[Union[int, str]] = None,
) -> AudioDeviceStatus:
    """Inspect local audio input/output availability via PortAudio."""
    try:
        import sounddevice as sd
    except Exception as exc:
        return AudioDeviceStatus(
            has_input=False,
            has_output=False,
            error=f"sounddevice/PortAudio unavailable: {exc}",
        )

    input_name: Optional[str] = None
    output_name: Optional[str] = None
    has_input = False
    has_output = False
    errors = []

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
    )


class MicrophoneStream:
    """Async 16 kHz mono float32 microphone stream with bounded frame queue."""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_samples: int = 512,
        device: Optional[Union[int, str]] = None,
        max_queue_frames: int = 200,
    ) -> None:
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.device = device
        self.max_queue_frames = max_queue_frames
        self._queue: Optional[asyncio.Queue] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stream = None
        self._running = False
        self._device_sample_rate: int = sample_rate

    def _downsample_to_target(self, chunk: np.ndarray) -> np.ndarray:
        src_sr = self._device_sample_rate
        dst_sr = self.sample_rate
        if src_sr == dst_sr or chunk.size == 0:
            return chunk
        if src_sr % dst_sr == 0:
            factor = src_sr // dst_sr
            usable = (chunk.size // factor) * factor
            if usable > 0:
                return chunk[:usable].reshape(-1, factor).mean(axis=1).astype(np.float32)
        target_len = max(1, int(round(chunk.size * (dst_sr / float(src_sr)))))
        x_old = np.linspace(0.0, 1.0, num=chunk.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        return np.interp(x_new, x_old, chunk).astype(np.float32)

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            logger.debug("Microphone stream status: %s", status)
        if not self._running or self._queue is None or self._loop is None:
            return
        raw = indata[:, 0].copy() if indata.ndim > 1 else indata.flatten().copy()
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
        """Open and start the microphone capture stream."""
        if self._running:
            return

        try:
            import sounddevice as sd
        except Exception as exc:
            raise AudioDeviceError(f"sounddevice unavailable: {exc}") from exc

        self._loop = asyncio.get_running_loop()
        self._queue = asyncio.Queue(maxsize=self.max_queue_frames)
        self._running = True

        try:
            in_info = sd.query_devices(device=self.device, kind="input")
            native_sr = int(round(float(in_info.get("default_samplerate", self.sample_rate))))
            self._device_sample_rate = native_sr if native_sr >= self.sample_rate else self.sample_rate
            device_blocksize = max(
                self.chunk_samples,
                int(round(self.chunk_samples * (self._device_sample_rate / float(self.sample_rate)))),
            )

            self._stream = sd.InputStream(
                samplerate=self._device_sample_rate,
                channels=1,
                dtype="float32",
                blocksize=device_blocksize,
                device=self.device,
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:
            self._running = False
            self._stream = None
            msg = str(exc)
            if "permission" in msg.lower() or "denied" in msg.lower() or "not authorized" in msg.lower():
                raise MicrophonePermissionError(
                    "Microphone access denied by macOS. Grant permission in "
                    "System Settings > Privacy & Security > Microphone for your terminal."
                ) from exc
            raise AudioDeviceError(
                f"Failed to open microphone stream: {msg}. "
                "Verify microphone permissions in System Settings > Privacy & Security > Microphone."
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
        """Close and release the microphone stream."""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.debug("Error closing microphone stream: %s", exc)
            finally:
                self._stream = None
        self.flush()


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
    ) -> None:
        self.output_device = output_device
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

    def _play_blocking(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Play float32 samples synchronously in chunks; returns False if interrupted."""
        if samples.size == 0 or self._stop_event.is_set():
            return not self._stop_event.is_set()

        import sounddevice as sd

        out_sr = self._query_output_samplerate(sample_rate)
        resampled = self._resample_for_output(samples, sample_rate, out_sr)
        audio = np.asarray(resampled, dtype=np.float32).reshape(-1, 1)
        block_frames = max(256, int(out_sr * 0.025))  # ~25 ms blocks
        idx = 0
        total = audio.shape[0]

        self._playing = True
        self._tts_analyzer.reset(self.profile_key)
        try:
            with sd.OutputStream(
                samplerate=out_sr,
                channels=1,
                dtype="float32",
                device=self.output_device,
                blocksize=block_frames,
            ) as stream:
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
        sync_queue: "thread_queue.Queue[Optional[Tuple[np.ndarray, int]]]",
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

                samples, sample_rate = item
                if samples.size == 0:
                    continue

                if stream is None or out_sr is None:
                    out_sr = self._query_output_samplerate(sample_rate)
                    block_frames = max(256, int(out_sr * 0.025))
                    stream = sd.OutputStream(
                        samplerate=out_sr,
                        channels=1,
                        dtype="float32",
                        device=self.output_device,
                        blocksize=block_frames,
                    )
                    stream.start()
                    try:
                        stream_latency = max(0.0, min(0.16, float(getattr(stream, "latency", 0.0) or 0.0)))
                    except (TypeError, ValueError):
                        stream_latency = 0.0

                resampled = self._resample_for_output(samples, sample_rate, out_sr)
                audio = np.asarray(resampled, dtype=np.float32).reshape(-1, 1)
                block_frames = max(256, int(out_sr * 0.025))
                idx = 0
                total = audio.shape[0]
                while idx < total:
                    if self._stop_event.is_set():
                        return False
                    end = min(total, idx + block_frames)
                    self._emit_playback_chunk(audio[idx:end, 0], out_sr, stream_latency)
                    stream.write(audio[idx:end])
                    idx = end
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
        sync_queue: "thread_queue.Queue[Optional[Tuple[np.ndarray, int]]]",
    ) -> bool:
        """Play prefetched audio chunks continuously with zero inter-sentence stream gaps."""
        if self._stop_event.is_set():
            return False
        return await asyncio.to_thread(self._play_queue_blocking, sync_queue)
