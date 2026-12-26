"""Local speech-to-text powered by Whisper.cpp with Apple Silicon acceleration."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("jarvis.voice.stt")

_ARTIFACT_RE = re.compile(r"(\[[^\]]*\]|\([^\)]*\))")


class WhisperSTTError(RuntimeError):
    """Raised when local Whisper.cpp speech recognition fails or is unavailable."""


class WhisperSTT:
    """Wrapper around `pywhispercpp` (ggml Metal/Accelerate on Apple Silicon)."""

    def __init__(
        self,
        model_name: str = "vaani-1-asr",
        models_dir: str = "models/whisper",
        n_threads: int = 4,
        language: str = "en",
        initial_prompt: Optional[str] = None,
    ) -> None:
        self.model_name = model_name
        self.models_dir = Path(models_dir)
        self.n_threads = n_threads
        self.language = language
        self.initial_prompt = initial_prompt
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def resolve_model_path(self) -> Optional[Path]:
        """Return the expected local model file path if present."""
        direct = Path(self.model_name)
        if direct.is_file():
            return direct
        candidate = self.models_dir / f"ggml-{self.model_name}.bin"
        if candidate.is_file():
            return candidate
        return None

    def load(self) -> None:
        """Load the Whisper.cpp model into memory (with Apple Silicon Metal GPU)."""
        if self._model is not None:
            return

        try:
            from pywhispercpp.model import Model
        except ImportError as exc:
            raise WhisperSTTError(
                "pywhispercpp is not installed. Run `pip install -r requirements.txt`."
            ) from exc

        model_path = self.resolve_model_path()
        if model_path is None:
            raise WhisperSTTError(
                f"Whisper model '{self.model_name}' not found in '{self.models_dir}'. "
                "Download it first before starting voice mode."
            )

        self.models_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Loading Whisper.cpp model '%s' from %s (threads=%d)...",
            self.model_name,
            model_path,
            self.n_threads,
        )
        self._model = Model(
            str(model_path),
            models_dir=str(self.models_dir),
            n_threads=self.n_threads,
            print_realtime=False,
            print_progress=False,
            print_timestamps=False,
            redirect_whispercpp_logs_to=None,
        )

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe a mono float32 audio buffer to text."""
        if audio.size == 0:
            return ""

        if self._model is None:
            self.load()

        samples = np.asarray(audio, dtype=np.float32).flatten()
        if sample_rate != 16000 and samples.size > 0:
            # Simple linear resampling if non-16kHz audio is passed
            duration = samples.shape[0] / float(sample_rate)
            target_len = max(1, int(duration * 16000))
            x_old = np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)

        # Normalize only if clipping; Whisper expects [-1, 1] float32
        peak = float(np.max(np.abs(samples)))
        if peak > 1.0:
            samples = samples / peak

        assert self._model is not None
        if self.model_name.endswith(".en"):
            lang_arg = "en"
        elif self.language and self.language.lower() in {"en", "hi", "auto"}:
            # Allow auto-detection for multilingual models like vaani-1-asr unless explicitly pinned
            lang_arg = "" if self.language.lower() in {"auto", "en"} and "vaani" in self.model_name.lower() else self.language.lower()
        else:
            lang_arg = ""

        transcribe_kwargs: dict = {
            "language": lang_arg,
            "n_threads": self.n_threads,
        }
        if self.initial_prompt:
            transcribe_kwargs["initial_prompt"] = self.initial_prompt

        segments = self._model.transcribe(samples, **transcribe_kwargs)
        raw_text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
        cleaned = _ARTIFACT_RE.sub("", raw_text)
        cleaned = " ".join(cleaned.split()).strip()
        return cleaned
