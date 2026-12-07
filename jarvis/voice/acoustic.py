"""Local acoustic intelligence: spectral noise suppression, echo rejection, and overlap detection."""

from __future__ import annotations

import collections
from typing import Optional

import numpy as np


class SpectralNoiseSuppressor:
    """Lightweight pure-NumPy high-pass + spectral subtraction denoiser for 16 kHz speech."""

    def __init__(self, sample_rate: int = 16000, oversubtract: float = 1.2) -> None:
        self.sample_rate = sample_rate
        self.oversubtract = oversubtract
        self._noise_floor: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._noise_floor = None

    def suppress(self, samples: np.ndarray) -> np.ndarray:
        """Apply DC removal, 80 Hz high-pass, and gentle spectral noise gating."""
        audio = np.asarray(samples, dtype=np.float32).flatten()
        if audio.size < 256:
            return audio

        # Remove DC offset + simple 1st-order high-pass (~80 Hz at 16 kHz)
        audio = audio - float(np.mean(audio))
        hp = np.empty_like(audio)
        hp[0] = audio[0]
        alpha = 0.97
        for i in range(1, audio.size):
            hp[i] = alpha * (hp[i - 1] + audio[i] - audio[i - 1])

        n_fft = 512
        hop = 256
        if hp.size < n_fft:
            return hp

        win = np.sqrt(np.hanning(n_fft)).astype(np.float32)
        frames = []
        for start in range(0, hp.size - n_fft + 1, hop):
            frames.append(hp[start : start + n_fft] * win)
        if not frames:
            return hp

        stft = np.fft.rfft(np.stack(frames, axis=0), axis=1)
        mag = np.abs(stft)
        phase = np.angle(stft)

        # Estimate stationary noise floor from lowest-energy 20% of frames
        frame_energies = np.mean(mag * mag, axis=1)
        k = max(1, int(len(frame_energies) * 0.2))
        quiet_idx = np.argsort(frame_energies)[:k]
        noise_mag = np.mean(mag[quiet_idx], axis=0)

        if self._noise_floor is None:
            self._noise_floor = noise_mag
        else:
            self._noise_floor = 0.8 * self._noise_floor + 0.2 * noise_mag

        # Spectral floor at 15% to preserve natural speech timbre for speaker embeddings
        cleaned_mag = np.maximum(mag - self.oversubtract * self._noise_floor, 0.15 * mag)
        cleaned_stft = cleaned_mag * np.exp(1j * phase)
        inv = np.fft.irfft(cleaned_stft, n=n_fft, axis=1).astype(np.float32)

        out = np.zeros(hp.size, dtype=np.float32)
        norm = np.zeros(hp.size, dtype=np.float32)
        for idx, start in enumerate(range(0, hp.size - n_fft + 1, hop)):
            out[start : start + n_fft] += inv[idx] * win
            norm[start : start + n_fft] += win * win

        valid = norm > 0.25
        out[valid] /= norm[valid]
        return out


class EchoSuppressor:
    """Tracks recent TTS playback reference to detect and reject assistant self-echo."""

    def __init__(self, max_ref_seconds: float = 4.0, sample_rate: int = 16000) -> None:
        self.sample_rate = sample_rate
        self._max_samples = int(max_ref_seconds * sample_rate)
        self._ref_buffer: collections.deque = collections.deque(maxlen=self._max_samples)

    def push_playback_reference(self, samples: np.ndarray, orig_sr: int) -> None:
        """Record synthesized TTS audio (resampled to 16 kHz) as echo reference."""
        if samples.size == 0:
            return
        arr = np.asarray(samples, dtype=np.float32).flatten()
        if orig_sr != self.sample_rate:
            target_len = max(1, int(round(arr.shape[0] * (self.sample_rate / float(orig_sr)))))
            arr = np.interp(
                np.linspace(0.0, 1.0, num=target_len, endpoint=False),
                np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False),
                arr,
            ).astype(np.float32)
        self._ref_buffer.extend(arr.tolist())

    def clear(self) -> None:
        self._ref_buffer.clear()

    def is_self_echo(self, mic_audio: np.ndarray, corr_threshold: float = 0.55) -> bool:
        """Check normalized cross-correlation peak against recent TTS playback."""
        if len(self._ref_buffer) < 1600 or mic_audio.size < 1600:
            return False

        ref = np.array(self._ref_buffer, dtype=np.float32)
        mic = np.asarray(mic_audio, dtype=np.float32).flatten()
        mic_norm = float(np.linalg.norm(mic))
        if mic_norm < 1e-5:
            return False

        # Compare against tail window of reference using normalized FFT correlation
        win_len = min(mic.size, ref.size)
        mic_seg = mic[:win_len]
        ref_seg = ref[-min(ref.size, win_len * 2) :]
        if ref_seg.size < win_len:
            return False

        # Fast normalized sliding correlation via FFT
        n_fft = 1 << int(np.ceil(np.log2(ref_seg.size + win_len)))
        corr = np.fft.irfft(
            np.fft.rfft(ref_seg, n=n_fft) * np.conj(np.fft.rfft(mic_seg, n=n_fft)),
            n=n_fft,
        )
        ref_energy = float(np.sqrt(np.mean(ref_seg * ref_seg)))
        mic_energy = float(np.sqrt(np.mean(mic_seg * mic_seg)))
        denom = max(1e-6, win_len * ref_energy * mic_energy)
        peak_corr = float(np.max(np.abs(corr[: ref_seg.size]))) / denom
        return peak_corr >= corr_threshold
