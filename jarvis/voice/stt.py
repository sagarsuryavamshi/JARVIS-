"""Local speech-to-text powered by Whisper.cpp / Vaani-1 ASR across macOS, Windows, and Linux."""

from __future__ import annotations

import importlib.util
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from jarvis.platform.audio_backend import prepare_pcm_for_asr
from jarvis.platform.detection import detect_platform_info

logger = logging.getLogger("jarvis.voice.stt")

_ARTIFACT_RE = re.compile(r"(\[[^\]]*\]|\([^\)]*\))")


class WhisperSTTError(RuntimeError):
    """Raised when local Whisper.cpp speech recognition fails or is unavailable."""


@dataclass(frozen=True)
class ASRBackendDescriptor:
    """Compatibility & runtime compute descriptor for local Whisper/Vaani-1 ASR."""

    model_name: str
    model_path: Optional[str]
    model_exists: bool
    os_family: str
    architecture: str
    pywhispercpp_available: bool
    preferred_compute_backend: str
    vaani_multilingual_ready: bool
    supported_languages: Tuple[str, ...]
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["supported_languages"] = list(self.supported_languages)
        return d


def inspect_asr_runtime_compatibility(
    *,
    model_name: str = "vaani-1-asr",
    models_dir: str = "models/whisper",
    os_family: Optional[str] = None,
    architecture: Optional[str] = None,
    gpu_vendor: Optional[str] = None,
) -> ASRBackendDescriptor:
    """Inspect local pywhispercpp & Vaani-1 GGML model compatibility across OS families."""
    pinfo = detect_platform_info() if (os_family is None or architecture is None) else None
    fam = os_family or (pinfo.os_family if pinfo else "unknown")
    arch = architecture or (pinfo.architecture if pinfo else "unknown")
    pywhisper_installed = importlib.util.find_spec("pywhispercpp") is not None

    direct = Path(model_name)
    cand = Path(models_dir) / f"ggml-{model_name}.bin"
    resolved = direct if direct.is_file() else (cand if cand.is_file() else None)

    gpu = (gpu_vendor or "").strip().lower()
    if fam == "macos" and arch == "arm64":
        compute = "apple_metal"
        notes = "Apple Silicon Metal + Accelerate acceleration via pywhispercpp."
    elif gpu == "nvidia":
        compute = "cuda" if pywhisper_installed else "cpu"
        notes = "NVIDIA GPU CUDA acceleration when pywhispercpp is compiled with GGML_CUDA, otherwise CPU."
    elif gpu in {"amd", "intel"} and fam == "windows":
        compute = "vulkan" if pywhisper_installed else "cpu"
        notes = "Windows CPU / Vulkan compatible GGUF/GGML execution via pywhispercpp."
    else:
        compute = "cpu"
        notes = f"Cross-platform CPU inference on {fam}/{arch} via pywhispercpp."

    if not pywhisper_installed:
        notes += " (`pywhispercpp` package is not installed in this environment.)"
    elif resolved is None:
        notes += f" (Model file `ggml-{model_name}.bin` not found in `{models_dir}`.)"

    langs: Tuple[str, ...] = ("en", "hi", "hinglish") if "vaani" in model_name.lower() else ("en",)
    return ASRBackendDescriptor(
        model_name=model_name,
        model_path=str(resolved) if resolved else None,
        model_exists=resolved is not None,
        os_family=fam,
        architecture=arch,
        pywhispercpp_available=pywhisper_installed,
        preferred_compute_backend=compute,
        vaani_multilingual_ready=(resolved is not None and pywhisper_installed),
        supported_languages=langs,
        notes=notes,
    )


class WhisperSTT:
    """Wrapper around `pywhispercpp` (Metal on Apple Silicon, CPU/CUDA/Vulkan on Windows & Linux)."""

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

    @property
    def compute_backend(self) -> str:
        return self.inspect_runtime().preferred_compute_backend

    def inspect_runtime(
        self,
        *,
        os_family: Optional[str] = None,
        architecture: Optional[str] = None,
        gpu_vendor: Optional[str] = None,
    ) -> ASRBackendDescriptor:
        """Return structured runtime/compute compatibility for the active or target host."""
        return inspect_asr_runtime_compatibility(
            model_name=self.model_name,
            models_dir=str(self.models_dir),
            os_family=os_family,
            architecture=architecture,
            gpu_vendor=gpu_vendor,
        )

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
        """Load the Whisper.cpp model into memory on the active platform's compute backend."""
        if self._model is not None:
            return

        try:
            from pywhispercpp.model import Model
        except ImportError as exc:
            raise WhisperSTTError(
                "pywhispercpp is not installed in the active environment. Install backend requirements first."
            ) from exc

        model_path = self.resolve_model_path()
        if model_path is None:
            raise WhisperSTTError(
                f"ASR model '{self.model_name}' was not found in '{self.models_dir}'. "
                "Place the local GGML model file there before starting voice mode."
            )

        self.models_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Loading Whisper.cpp model '%s' from %s (backend=%s, threads=%d)...",
            self.model_name,
            model_path,
            self.compute_backend,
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

    def _effective_language_arg(self) -> str:
        if self.model_name.endswith(".en"):
            return "en"
        if self.language and self.language.lower() in {"en", "hi", "auto"}:
            # Allow multilingual auto-detection for Vaani-1 so EN/Hindi/Hinglish are preserved natively
            if self.language.lower() in {"auto", "en"} and "vaani" in self.model_name.lower():
                return ""
            return self.language.lower()
        return ""

    def transcribe_with_details(self, audio: np.ndarray, sample_rate: int = 16000) -> Dict[str, Any]:
        """Transcribe PCM audio to raw + cleaned transcripts without forced English translation."""
        if audio.size == 0:
            return {
                "raw_text": "",
                "text": "",
                "language": self.language,
                "model_name": self.model_name,
                "compute_backend": self.compute_backend,
                "elapsed_ms": 0.0,
            }

        t0 = time.perf_counter()
        if self._model is None:
            self.load()

        samples = prepare_pcm_for_asr(
            audio,
            src_sample_rate=sample_rate,
            target_sample_rate=16000,
            clip_peak=True,
        )

        assert self._model is not None
        lang_arg = self._effective_language_arg()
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
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "raw_text": raw_text,
            "text": cleaned,
            "language": lang_arg or "auto",
            "model_name": self.model_name,
            "compute_backend": self.compute_backend,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe a mono float32 audio buffer to cleaned text."""
        return str(self.transcribe_with_details(audio, sample_rate=sample_rate).get("text", ""))
