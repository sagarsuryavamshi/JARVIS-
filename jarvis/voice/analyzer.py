"""Real-time local FFT audio analysis for speech-synchronized 3D visual animation."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class AudioAnalysisFrame:
    """Lightweight normalized audio metrics (zero raw PCM retained or transmitted)."""

    rms: float = 0.0
    peak: float = 0.0
    low: float = 0.0
    mid: float = 0.0
    high: float = 0.0
    brightness: float = 0.0
    speech_activity: float = 0.0
    silence_duration_ms: float = 0.0
    intensity_delta: float = 0.0
    source: str = "idle"
    profile_key: str = "user"
    timestamp: float = 0.0

    def is_silent(self) -> bool:
        return self.rms <= 1e-4 and self.peak <= 1e-4

    def to_payload(self, seq: int = 0) -> Dict[str, object]:
        """Serialize into the compact `/ws/desktop` `audio_level` payload."""
        mic_lvl = round(self.rms, 4) if self.source == "mic" else 0.0
        play_lvl = round(self.rms, 4) if self.source == "tts" else 0.0
        return {
            "mic": mic_lvl,
            "playback": play_lvl,
            "brightness": round(self.brightness, 4),
            "rms": round(self.rms, 4),
            "peak": round(self.peak, 4),
            "low": round(self.low, 4),
            "mid": round(self.mid, 4),
            "high": round(self.high, 4),
            "speech": round(self.speech_activity, 4),
            "silence_ms": round(self.silence_duration_ms, 1),
            "delta": round(self.intensity_delta, 4),
            "source": self.source,
            "seq": seq,
        }


@dataclass
class _ProfileEnvelopeState:
    """Independent per-voice adaptive envelope and attack/release smoother state."""

    noise_floor_db: float = -54.0
    ceiling_db: float = -14.0
    rms_smooth: float = 0.0
    peak_smooth: float = 0.0
    low_smooth: float = 0.0
    mid_smooth: float = 0.0
    high_smooth: float = 0.0
    bright_smooth: float = 0.0
    speech_smooth: float = 0.0
    delta_smooth: float = 0.0
    prev_inst_rms: float = 0.0
    silence_ms: float = 0.0
    hangover_s: float = 0.0
    consecutive_active: int = 0
    last_time: float = field(default_factory=time.monotonic)

    def reset_channels(self, now: float) -> None:
        self.rms_smooth = 0.0
        self.peak_smooth = 0.0
        self.low_smooth = 0.0
        self.mid_smooth = 0.0
        self.high_smooth = 0.0
        self.bright_smooth = 0.0
        self.speech_smooth = 0.0
        self.delta_smooth = 0.0
        self.prev_inst_rms = 0.0
        self.silence_ms = 0.0
        self.hangover_s = 0.0
        self.consecutive_active = 0
        self.last_time = now


class RealtimeAudioAnalyzer:
    """Computes FFT spectral bands, adaptive normalization, noise/impulse gating, and smoothing."""

    LOW_MIN_HZ = 80.0
    LOW_MAX_HZ = 320.0
    MID_MAX_HZ = 2400.0
    HIGH_MAX_HZ = 7600.0

    def __init__(
        self,
        *,
        base_noise_floor_db: float = -54.0,
        default_ceiling_db: float = -14.0,
        attack_tau_s: float = 0.032,
        release_tau_s: float = 0.145,
        band_release_tau_s: float = 0.120,
        delta_release_tau_s: float = 0.085,
        speech_hangover_s: float = 0.18,
    ) -> None:
        self.base_noise_floor_db = float(base_noise_floor_db)
        self.default_ceiling_db = float(default_ceiling_db)
        self.attack_tau_s = float(attack_tau_s)
        self.release_tau_s = float(release_tau_s)
        self.band_release_tau_s = float(band_release_tau_s)
        self.delta_release_tau_s = float(delta_release_tau_s)
        self.speech_hangover_s = float(speech_hangover_s)

        self._profiles: Dict[str, _ProfileEnvelopeState] = {}
        self._fft_cache: Dict[
            Tuple[int, int],
            Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}

    def _get_state(self, profile_key: str) -> _ProfileEnvelopeState:
        key = (profile_key or "user").strip().lower()
        state = self._profiles.get(key)
        if state is None:
            state = _ProfileEnvelopeState(
                noise_floor_db=self.base_noise_floor_db,
                ceiling_db=self.default_ceiling_db,
            )
            self._profiles[key] = state
        return state

    def _get_fft_plan(
        self,
        n_samples: int,
        sample_rate: int,
    ) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        key = (n_samples, sample_rate)
        cached = self._fft_cache.get(key)
        if cached is not None:
            return cached

        win = np.hanning(n_samples).astype(np.float32)
        # Coherent power correction factor for Parseval scaling with Hann window
        win_energy = float(np.sum(win * win))
        power_scale = max(1e-9, win_energy * float(n_samples))
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / float(max(1, sample_rate)))

        low_mask = (freqs >= self.LOW_MIN_HZ) & (freqs < self.LOW_MAX_HZ)
        mid_mask = (freqs >= self.LOW_MAX_HZ) & (freqs < self.MID_MAX_HZ)
        hi_cap = min(self.HIGH_MAX_HZ, float(sample_rate) * 0.48)
        high_mask = (freqs >= self.MID_MAX_HZ) & (freqs <= max(self.MID_MAX_HZ + 1.0, hi_cap))
        full_mask = (freqs >= self.LOW_MIN_HZ) & (freqs <= max(self.MID_MAX_HZ + 1.0, hi_cap))

        plan = (win, power_scale, low_mask, mid_mask, high_mask, full_mask)
        if len(self._fft_cache) > 16:
            self._fft_cache.clear()
        self._fft_cache[key] = plan
        return plan

    @staticmethod
    def _exp_smooth(current: float, target: float, dt: float, attack_tau: float, release_tau: float) -> float:
        tau = attack_tau if target >= current else release_tau
        alpha = 1.0 - math.exp(-max(1e-4, dt) / max(1e-4, tau))
        return current + (target - current) * alpha

    @staticmethod
    def _clamp01(v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    @staticmethod
    def _db_to_unit(db: float, floor_db: float, ceiling_db: float) -> float:
        if db <= floor_db:
            return 0.0
        span = max(6.0, ceiling_db - floor_db)
        return max(0.0, min(1.0, (db - floor_db) / span))

    def reset(self, profile_key: Optional[str] = None) -> None:
        """Reset smoothed levels immediately (e.g., on mute, interrupt, or stop)."""
        now = time.monotonic()
        if profile_key is None:
            for st in self._profiles.values():
                st.reset_channels(now)
        else:
            key = profile_key.strip().lower()
            if key in self._profiles:
                self._profiles[key].reset_channels(now)

    def analyze_frame(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        *,
        source: str = "mic",
        profile_key: str = "user",
        vad_prob: Optional[float] = None,
        in_speech: Optional[bool] = None,
        now: Optional[float] = None,
    ) -> AudioAnalysisFrame:
        """Analyze one short audio chunk (typically 25–32 ms) into normalized spectral telemetry."""
        ts = time.monotonic() if now is None else float(now)
        st = self._get_state(profile_key)
        dt = max(0.005, min(0.25, ts - st.last_time)) if st.last_time > 0 else max(0.005, samples.size / max(1, sample_rate))
        st.last_time = ts

        arr = np.asarray(samples, dtype=np.float32).ravel()
        if arr.size < 8:
            st.silence_ms += dt * 1000.0
            return AudioAnalysisFrame(
                source=source,
                profile_key=profile_key,
                silence_duration_ms=st.silence_ms,
                timestamp=ts,
            )

        # Remove DC offset cleanly for accurate low-band FFT and RMS
        centered = arr - float(np.mean(arr))
        raw_peak = float(np.max(np.abs(centered)))
        mean_sq = float(np.mean(centered * centered))
        if not math.isfinite(mean_sq) or mean_sq <= 1e-14:
            st.silence_ms += dt * 1000.0
            st.rms_smooth = self._exp_smooth(st.rms_smooth, 0.0, dt, self.attack_tau_s, self.release_tau_s)
            st.peak_smooth = self._exp_smooth(st.peak_smooth, 0.0, dt, self.attack_tau_s, self.band_release_tau_s)
            st.low_smooth = self._exp_smooth(st.low_smooth, 0.0, dt, self.attack_tau_s, self.band_release_tau_s)
            st.mid_smooth = self._exp_smooth(st.mid_smooth, 0.0, dt, self.attack_tau_s, self.band_release_tau_s)
            st.high_smooth = self._exp_smooth(st.high_smooth, 0.0, dt, self.attack_tau_s, self.band_release_tau_s)
            st.speech_smooth = self._exp_smooth(st.speech_smooth, 0.0, dt, self.attack_tau_s, self.release_tau_s)
            st.delta_smooth = self._exp_smooth(st.delta_smooth, 0.0, dt, 0.015, self.delta_release_tau_s)
            st.prev_inst_rms = 0.0
            return AudioAnalysisFrame(
                rms=self._clamp01(st.rms_smooth),
                peak=self._clamp01(st.peak_smooth),
                low=self._clamp01(st.low_smooth),
                mid=self._clamp01(st.mid_smooth),
                high=self._clamp01(st.high_smooth),
                brightness=self._clamp01(st.bright_smooth),
                speech_activity=self._clamp01(st.speech_smooth),
                silence_duration_ms=st.silence_ms,
                intensity_delta=self._clamp01(st.delta_smooth),
                source=source,
                profile_key=profile_key,
                timestamp=ts,
            )

        raw_rms = math.sqrt(mean_sq)
        crest_factor = raw_peak / max(raw_rms, 1e-7)

        # Windowed FFT spectral decomposition (zero frequencies < 80 Hz excluded)
        win, power_scale, low_mask, mid_mask, high_mask, full_mask = self._get_fft_plan(
            centered.size, max(8000, int(sample_rate))
        )
        spec = np.fft.rfft(centered * win)
        mag_sq = (spec.real * spec.real + spec.imag * spec.imag)
        # Double interior bins for one-sided Parseval conservation
        if mag_sq.size > 2:
            mag_sq = mag_sq.copy()
            mag_sq[1:-1] *= 2.0

        def _band_rms(mask: np.ndarray) -> float:
            if not np.any(mask):
                return 0.0
            energy = float(np.sum(mag_sq[mask])) / power_scale
            return math.sqrt(max(0.0, energy))

        inband_rms = max(_band_rms(full_mask), 1e-7)
        low_rms = _band_rms(low_mask)
        mid_rms = _band_rms(mid_mask)
        high_rms = _band_rms(high_mask)

        # Use voice-band RMS (ignoring sub-80 Hz rumble/fan vibrations)
        inband_db = 20.0 * math.log10(max(inband_rms, 1e-7))
        peak_db = 20.0 * math.log10(max(raw_peak * 0.72, 1e-7))
        low_db = 20.0 * math.log10(max(low_rms, 1e-7))
        mid_db = 20.0 * math.log10(max(mid_rms, 1e-7))
        high_db = 20.0 * math.log10(max(high_rms, 1e-7))

        # Vocal harmonicity hint: speech concentrates meaningful mid-band energy over pure click noise
        mid_ratio = (mid_rms * mid_rms) / max(1e-12, low_rms * low_rms + mid_rms * mid_rms + high_rms * high_rms)
        hf_ratio = (high_rms * high_rms) / max(1e-12, low_rms * low_rms + mid_rms * mid_rms + high_rms * high_rms)

        # Noise / speech gating
        is_mic = source == "mic"
        raw_speech = 0.0
        if is_mic:
            # Update slow adaptive stationary noise floor during non-speech windows
            likely_noise = (vad_prob is not None and vad_prob < 0.25) or (
                vad_prob is None and inband_db < st.noise_floor_db + 5.0
            )
            if likely_noise and not in_speech:
                floor_target = max(self.base_noise_floor_db - 4.0, min(-34.0, inband_db + 3.0))
                rate = 0.14 if floor_target < st.noise_floor_db else 0.025
                st.noise_floor_db = st.noise_floor_db + (floor_target - st.noise_floor_db) * rate

            eff_floor_db = max(self.base_noise_floor_db, st.noise_floor_db + 3.0)

            # Reject impulsive keystrokes / mouse clicks (very high crest factor without sustained speech)
            is_impulse = crest_factor > 5.8 and (vad_prob is None or vad_prob < 0.45)

            if vad_prob is not None:
                # Combined VAD + harmonic whisper preservation + hangover for short syllable pauses
                whisper_hint = inband_db > (eff_floor_db + 3.0) and mid_ratio > 0.28 and not is_impulse
                if vad_prob >= 0.35 or in_speech:
                    st.consecutive_active += 1
                    st.hangover_s = self.speech_hangover_s
                    raw_speech = max(float(vad_prob), 0.55 if in_speech else 0.35)
                elif vad_prob >= 0.20 and whisper_hint:
                    st.consecutive_active += 1
                    st.hangover_s = max(st.hangover_s, 0.10)
                    raw_speech = float(vad_prob) * 1.4
                elif st.hangover_s > 0.0 and inband_db > eff_floor_db:
                    st.hangover_s = max(0.0, st.hangover_s - dt)
                    raw_speech = 0.30 * (st.hangover_s / max(0.05, self.speech_hangover_s))
                else:
                    st.hangover_s = 0.0
                    st.consecutive_active = 0
                    raw_speech = 0.0

                # Gate non-speech background disturbances (fans, keyboard clicks, distant hum)
                if is_impulse and st.consecutive_active < 2:
                    raw_speech = 0.0
            else:
                # Heuristic fallback when no VAD probability was supplied
                if not is_impulse and inband_db > eff_floor_db + 3.0 and (mid_ratio > 0.22 or inband_db > eff_floor_db + 10.0):
                    raw_speech = self._db_to_unit(inband_db, eff_floor_db, eff_floor_db + 18.0)
                    st.hangover_s = self.speech_hangover_s
                    st.consecutive_active += 1
                elif st.hangover_s > 0.0 and inband_db > eff_floor_db:
                    st.hangover_s = max(0.0, st.hangover_s - dt)
                    raw_speech = 0.25
                else:
                    st.hangover_s = 0.0
                    st.consecutive_active = 0
                    raw_speech = 0.0

            gate = 1.0 if raw_speech >= 0.18 else 0.0
        else:
            # TTS output is trusted synthesized voice; gate strictly against pure silence / inter-word gaps
            eff_floor_db = -50.0
            above_floor = inband_db > eff_floor_db
            raw_speech = self._db_to_unit(inband_db, eff_floor_db, eff_floor_db + 14.0) if above_floor else 0.0
            gate = 1.0 if above_floor else 0.0

        # Per-voice adaptive ceiling normalization (keeps whispers visible and balances JARVIS vs FRIDAY)
        if gate > 0.0 and raw_speech >= 0.30:
            target_ceil = max(-28.0, min(-8.0, inband_db + 7.5))
            ceil_rate = 0.20 if target_ceil > st.ceiling_db else 0.02
            st.ceiling_db = st.ceiling_db + (target_ceil - st.ceiling_db) * ceil_rate

        eff_ceiling_db = max(eff_floor_db + 14.0, st.ceiling_db)

        if gate <= 0.0:
            inst_rms = 0.0
            inst_peak = 0.0
            inst_low = 0.0
            inst_mid = 0.0
            inst_high = 0.0
            inst_bright = 0.0
            st.silence_ms += dt * 1000.0
        else:
            # Boost soft speech gently while preventing loud clipping saturation via sqrt-compressed curve
            lin_rms = self._db_to_unit(inband_db, eff_floor_db, eff_ceiling_db)
            speech_weight = 0.45 + 0.55 * self._clamp01(raw_speech) if is_mic else 1.0
            inst_rms = self._clamp01((lin_rms ** 0.85) * speech_weight)
            inst_peak = self._clamp01((self._db_to_unit(peak_db, eff_floor_db, eff_ceiling_db) ** 0.85) * speech_weight)

            # Relative spectral gains so low/mid/high formants drive distinct visual layers
            inst_low = self._clamp01(self._db_to_unit(low_db + 4.5, eff_floor_db, eff_ceiling_db) * speech_weight)
            inst_mid = self._clamp01(self._db_to_unit(mid_db + 2.5, eff_floor_db, eff_ceiling_db) * speech_weight)
            inst_high = self._clamp01(self._db_to_unit(high_db + 8.5, eff_floor_db, eff_ceiling_db) * speech_weight)
            inst_bright = self._clamp01(0.65 * hf_ratio + 0.35 * inst_high)

            if inst_rms > 0.04 or raw_speech >= 0.30:
                st.silence_ms = 0.0
            else:
                st.silence_ms += dt * 1000.0

        # Positive intensity onset delta (drives syllable emphasis & subtle luminous pulses)
        raw_delta = max(0.0, inst_rms - st.prev_inst_rms) * 2.4 + max(0.0, inst_peak - st.peak_smooth) * 0.65
        inst_delta = self._clamp01(raw_delta)
        st.prev_inst_rms = inst_rms

        # Attack/release smoothing
        st.rms_smooth = self._exp_smooth(st.rms_smooth, inst_rms, dt, self.attack_tau_s, self.release_tau_s)
        st.peak_smooth = self._exp_smooth(st.peak_smooth, inst_peak, dt, 0.018, self.band_release_tau_s)
        st.low_smooth = self._exp_smooth(st.low_smooth, inst_low, dt, self.attack_tau_s, self.release_tau_s)
        st.mid_smooth = self._exp_smooth(st.mid_smooth, inst_mid, dt, self.attack_tau_s, self.band_release_tau_s)
        st.high_smooth = self._exp_smooth(st.high_smooth, inst_high, dt, 0.022, self.band_release_tau_s)
        st.bright_smooth = self._exp_smooth(st.bright_smooth, inst_bright, dt, 0.030, self.band_release_tau_s)
        st.speech_smooth = self._exp_smooth(st.speech_smooth, self._clamp01(raw_speech), dt, 0.035, 0.16)
        st.delta_smooth = self._exp_smooth(st.delta_smooth, inst_delta, dt, 0.012, self.delta_release_tau_s)

        return AudioAnalysisFrame(
            rms=self._clamp01(st.rms_smooth),
            peak=self._clamp01(st.peak_smooth),
            low=self._clamp01(st.low_smooth),
            mid=self._clamp01(st.mid_smooth),
            high=self._clamp01(st.high_smooth),
            brightness=self._clamp01(st.bright_smooth),
            speech_activity=self._clamp01(st.speech_smooth),
            silence_duration_ms=round(st.silence_ms, 1),
            intensity_delta=self._clamp01(st.delta_smooth),
            source=source,
            profile_key=profile_key,
            timestamp=ts,
        )
