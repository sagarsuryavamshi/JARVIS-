"""Local text-to-speech using Kokoro-82M ONNX with native macOS `say` fallback."""

from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger("jarvis.voice.tts")

# Maps human-readable identity voice descriptions to Kokoro v1.0 voice IDs.
VOICE_PROFILE_MAP: Dict[str, str] = {
    "british male": "bm_george",
    "british_male": "bm_george",
    "uk male": "bm_george",
    "british female": "bf_emma",
    "british_female": "bf_emma",
    "uk female": "bf_emma",
    "american male": "am_adam",
    "american_male": "am_adam",
    "us male": "am_adam",
    "american female": "af_heart",
    "american_female": "af_heart",
    "us female": "af_heart",
}

LANGUAGE_MAP: Dict[str, str] = {
    "en": "en-gb",
    "en-gb": "en-gb",
    "en-us": "en-us",
    "en_gb": "en-gb",
    "en_us": "en-us",
}


def resolve_kokoro_voice(voice: str, override: Optional[str] = None) -> str:
    """Resolve an identity voice description or Kokoro voice ID."""
    if override:
        return override.strip()
    normalized = voice.strip().lower()
    if normalized in VOICE_PROFILE_MAP:
        return VOICE_PROFILE_MAP[normalized]
    # Allow passing exact Kokoro voice IDs like bm_george, bm_daniel, af_heart, etc.
    if "_" in normalized and len(normalized) <= 32:
        return normalized
    return "bm_george"


def resolve_kokoro_lang(language: str, voice_id: str) -> str:
    """Map identity language code to Kokoro phonemizer language tag."""
    norm = language.strip().lower()
    if norm in LANGUAGE_MAP:
        if norm == "en" and voice_id.startswith(("a",)):
            return "en-us"
        return LANGUAGE_MAP[norm]
    if voice_id.startswith(("b",)):
        return "en-gb"
    return "en-us"


class VoiceSynthesizer:
    """Synthesizes speech locally via Kokoro-82M ONNX, falling back to macOS `say`."""

    def __init__(
        self,
        kokoro_model_path: str = "models/kokoro/kokoro-v1.0.onnx",
        kokoro_voices_path: str = "models/kokoro/voices-v1.0.bin",
        voice: str = "British male",
        language: str = "en",
        speaking_speed: float = 1.0,
        voice_override: Optional[str] = None,
        macos_fallback_voice: str = "Daniel",
    ) -> None:
        self.kokoro_model_path = Path(kokoro_model_path)
        self.kokoro_voices_path = Path(kokoro_voices_path)
        self.voice = voice
        self.language = language
        self.speaking_speed = speaking_speed
        self.voice_override = voice_override
        self.macos_fallback_voice = macos_fallback_voice

        self._kokoro = None
        self._backend: Optional[str] = None
        self._active_process: Optional[subprocess.Popen] = None

    @property
    def backend_name(self) -> str:
        if self._backend is None:
            self._init_backend()
        return self._backend or "unavailable"

    def configure_voice(
        self,
        voice: str,
        language: str = "en",
        speaking_speed: float = 1.0,
    ) -> None:
        """Update voice profile, language, and speaking speed at runtime."""
        self.voice = voice
        self.language = language
        self.speaking_speed = float(speaking_speed)

    def _init_backend(self) -> None:
        if self._kokoro is not None:
            self._backend = "kokoro-82m"
            return

        if self.kokoro_model_path.is_file() and self.kokoro_voices_path.is_file():
            try:
                from kokoro_onnx import Kokoro

                self._kokoro = Kokoro(
                    str(self.kokoro_model_path),
                    str(self.kokoro_voices_path),
                )
                self._backend = "kokoro-82m"
                logger.info(
                    "Kokoro-82M TTS initialized (voice='%s').",
                    resolve_kokoro_voice(self.voice, self.voice_override),
                )
                return
            except Exception as exc:
                logger.warning(
                    "Failed to initialize Kokoro-82M (%s); falling back to macOS `say`.",
                    exc,
                )

        if shutil.which("say"):
            self._backend = "macos-say"
            logger.info(
                "Using native macOS `say` TTS fallback (voice='%s').",
                self.macos_fallback_voice,
            )
        else:
            self._backend = "unavailable"
            logger.error("No local TTS backend available (Kokoro missing and `say` not found).")

    def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        """Synthesize text into (float32 mono samples, sample_rate)."""
        cleaned = text.strip()
        if not cleaned:
            return np.zeros(0, dtype=np.float32), 24000

        if self._backend is None:
            self._init_backend()

        if self._backend == "kokoro-82m" and self._kokoro is not None:
            voice_id = resolve_kokoro_voice(self.voice, self.voice_override)
            lang = resolve_kokoro_lang(self.language, voice_id)
            try:
                samples, sample_rate = self._kokoro.create(
                    cleaned,
                    voice=voice_id,
                    speed=self.speaking_speed,
                    lang=lang,
                )
                return np.asarray(samples, dtype=np.float32), int(sample_rate)
            except Exception as exc:
                logger.warning("Kokoro synthesis failed (%s); falling back to macOS `say`.", exc)

        return self._synthesize_macos_say(cleaned)

    def _synthesize_macos_say(self, text: str) -> Tuple[np.ndarray, int]:
        """Render speech via macOS `/usr/bin/say` into a WAV buffer for unified playback."""
        if not shutil.which("say"):
            raise RuntimeError("Neither Kokoro-82M nor macOS `say` is available for TTS.")

        rate_wpm = max(110, min(320, int(185 * self.speaking_speed)))
        fd, tmp_wav = tempfile.mkstemp(prefix="jarvis_tts_", suffix=".wav")
        os.close(fd)
        try:
            cmd = [
                "say",
                "-v",
                self.macos_fallback_voice,
                "-r",
                str(rate_wpm),
                "-o",
                tmp_wav,
                "--data-format=LEI16@24000",
                text,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"macOS `say` failed: {proc.stderr.strip()}")

            with wave.open(tmp_wav, "rb") as wf:
                sr = wf.getframerate()
                frames = wf.readframes(wf.getnframes())
                pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
                return pcm, sr
        finally:
            if os.path.exists(tmp_wav):
                os.unlink(tmp_wav)

    async def speak(self, text: str) -> None:
        """Synthesize and play speech via sounddevice (implements `SpeechOutput` protocol)."""
        samples, sample_rate = await asyncio.to_thread(self.synthesize, text)
        if samples.size == 0:
            return
        import sounddevice as sd

        await asyncio.to_thread(sd.play, samples, sample_rate, blocking=True)

    async def stop(self) -> None:
        """Stop active playback immediately."""
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass
        if self._active_process is not None and self._active_process.poll() is None:
            self._active_process.terminate()
