"""Modular multi-engine local TTS architecture (Qwen3-TTS, Chatterbox Multilingual, Kokoro-82M, macOS say)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform as _platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from jarvis.voice.expression import (
    ConversationalCueManager,
    ExpressionDirective,
    build_expression_directive,
    detect_speech_language,
)

logger = logging.getLogger("jarvis.voice.tts")


def is_apple_silicon_mlx_supported() -> bool:
    """Return True only on Apple Silicon macOS where `mlx_audio` is supported."""
    return sys.platform == "darwin" and _platform.machine().strip().lower() in {"arm64", "aarch64"}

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
    "hindi male": "hm_omega",
    "hindi_male": "hm_omega",
    "hindi female": "hf_alpha",
    "hindi_female": "hf_alpha",
}

LANGUAGE_MAP: Dict[str, str] = {
    "en": "en-gb",
    "en-gb": "en-gb",
    "en-us": "en-us",
    "en_gb": "en-gb",
    "en_us": "en-us",
    "hi": "hi",
    "hi-in": "hi",
    "hi_in": "hi",
}

MACOS_FALLBACK_FOR_KOKORO: Dict[str, str] = {
    "bm_george": "Daniel",
    "bm_daniel": "Daniel",
    "bm_fable": "Daniel",
    "bm_lewis": "Daniel",
    "bf_emma": "Serena",
    "bf_isabella": "Kate",
    "af_heart": "Samantha",
    "af_bella": "Samantha",
    "af_sarah": "Victoria",
    "af_nova": "Samantha",
    "am_adam": "Alex",
    "am_michael": "Alex",
    "hm_omega": "Neel",
    "hm_psi": "Neel",
    "hf_alpha": "Lekha",
    "hf_beta": "Lekha",
}

# Verified native speaker presets in Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice.
# Note: Native English presets are Ryan and Aiden (no dedicated British preset in 0.6B CustomVoice;
# Ryan with calm instruct approximates composed JARVIS delivery cleanly).
QWEN3_TTS_SPEAKERS: List[Dict[str, str]] = [
    {"id": "ryan", "label": "Ryan — Calm English Male (Qwen3-TTS)", "lang": "en"},
    {"id": "aiden", "label": "Aiden — Warm American Male (Qwen3-TTS)", "lang": "en"},
    {"id": "sohee", "label": "Sohee — Warm Expressive Female (Qwen3-TTS)", "lang": "en"},
    {"id": "serena", "label": "Serena — Gentle Warm Female (Qwen3-TTS)", "lang": "en"},
    {"id": "vivian", "label": "Vivian — Bright Clear Female (Qwen3-TTS)", "lang": "en"},
    {"id": "ono_anna", "label": "Ono Anna — Crisp Female (Qwen3-TTS)", "lang": "en"},
    {"id": "uncle_fu", "label": "Uncle Fu — Deep Mellow Male (Qwen3-TTS)", "lang": "en"},
    {"id": "dylan", "label": "Dylan — Clear Male (Qwen3-TTS)", "lang": "en"},
    {"id": "eric", "label": "Eric — Lively Male (Qwen3-TTS)", "lang": "en"},
]

_QWEN3_SPEAKER_IDS = {s["id"] for s in QWEN3_TTS_SPEAKERS}

_KOKORO_TO_QWEN_SPEAKER = {
    "bm_george": "ryan",
    "bm_daniel": "ryan",
    "bm_fable": "ryan",
    "bm_lewis": "aiden",
    "am_adam": "ryan",
    "am_michael": "aiden",
    "bf_emma": "serena",
    "bf_isabella": "serena",
    "af_heart": "sohee",
    "af_bella": "sohee",
    "af_sarah": "serena",
    "af_nova": "vivian",
}


def resolve_macos_fallback_voice(voice_id: str, default: str = "Daniel") -> str:
    return MACOS_FALLBACK_FOR_KOKORO.get(voice_id.strip().lower(), default)


def resolve_kokoro_voice(voice: str, override: Optional[str] = None) -> str:
    """Resolve an identity voice description or Kokoro voice ID."""
    if override:
        return override.strip()
    normalized = voice.strip().lower()
    if normalized in VOICE_PROFILE_MAP:
        return VOICE_PROFILE_MAP[normalized]
    # Map Qwen speaker IDs cleanly if Kokoro is active as fallback
    qwen_to_kokoro = {
        "ryan": "bm_george",
        "aiden": "am_adam",
        "uncle_fu": "bm_george",
        "dylan": "bm_daniel",
        "eric": "am_michael",
        "sohee": "af_heart",
        "serena": "bf_emma",
        "vivian": "af_nova",
        "ono_anna": "af_bella",
    }
    if normalized in qwen_to_kokoro:
        return qwen_to_kokoro[normalized]
    if "_" in normalized and len(normalized) <= 32:
        return normalized
    return "bm_george"


def resolve_kokoro_lang(language: str, voice_id: str) -> str:
    """Map identity language code & Kokoro voice prefix to phonemizer language tag."""
    norm = language.strip().lower()
    vid = voice_id.strip().lower()
    if vid.startswith("h"):
        return "hi"
    if norm in LANGUAGE_MAP or not norm:
        if vid.startswith("b"):
            return "en-gb"
        if vid.startswith("a"):
            return "en-us"
        return LANGUAGE_MAP.get(norm, "en-us")
    if vid.startswith("b"):
        return "en-gb"
    if vid.startswith("a"):
        return "en-us"
    return "en-us"


def resolve_qwen_speaker(voice: str, personality_id: str = "jarvis") -> str:
    """Map configured voice ID or personality to an official Qwen3-TTS CustomVoice preset."""
    low = (voice or "").strip().lower()
    if low in _QWEN3_SPEAKER_IDS:
        return low.title() if "_" not in low else "_".join(p.title() for p in low.split("_"))
    mapped = _KOKORO_TO_QWEN_SPEAKER.get(low)
    if mapped:
        return mapped.title() if "_" not in mapped else "_".join(p.title() for p in mapped.split("_"))
    return "Sohee" if personality_id.strip().lower() == "friday" else "Ryan"


@dataclass
class SpeechResult:
    samples: np.ndarray
    sample_rate: int
    engine: str
    synth_ms: float = 0.0


class BaseTTSProvider(ABC):
    """Consistent interface implemented by all local TTS backends."""

    name: str = "base"

    def __init__(self) -> None:
        self._last_error: Optional[str] = None
        self._loaded: bool = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @abstractmethod
    def is_available(self) -> bool:
        """Return whether required model files / runtime are present on disk."""

    @abstractmethod
    def supports_language(self, lang: str) -> bool:
        """Return whether this provider handles `lang` ('en', 'hi', 'hinglish')."""

    @abstractmethod
    def available_speakers(self) -> List[str]:
        """Return supported speaker identifiers."""

    @abstractmethod
    def load(self) -> None:
        """Ensure weights/runtime are ready."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float,
        volume: float,
        directive: Optional[ExpressionDirective] = None,
        personality_id: str = "jarvis",
    ) -> Tuple[np.ndarray, int]:
        """Generate mono float32 waveform and sample rate."""

    def configure(self, **kwargs: Any) -> None:
        pass

    def cancel(self) -> None:
        pass

    def release_memory(self) -> None:
        self._loaded = False

    def health(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "available": self.is_available(),
            "loaded": self._loaded,
            "last_error": self._last_error,
        }


class IsolatedTTSWorkerClient:
    """Manages one persistent `.venv-tts` subprocess for Qwen3-TTS and Chatterbox Multilingual."""

    def __init__(
        self,
        python_bin: str = ".venv-tts/bin/python",
        idle_unload_seconds: float = 180.0,
        request_timeout_seconds: float = 45.0,
    ) -> None:
        self.python_bin = python_bin
        self.idle_unload_seconds = idle_unload_seconds
        self.request_timeout_seconds = request_timeout_seconds
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._active_engine: Optional[str] = None
        self._last_rss_mb: float = 0.0
        self._last_error: Optional[str] = None
        self._last_used_at: float = 0.0
        self._idle_timer: Optional[threading.Timer] = None

    def _standalone_tts_paths(self) -> Optional[Tuple[Path, Path, Path]]:
        res_dir = os.environ.get("JARVIS_RESOURCES_DIR")
        if not res_dir:
            return None
        base = Path(res_dir)
        for rt in (base, base / "runtime"):
            py = rt / "python" / "bin" / "python3.12"
            py_home = rt / "python"
            tts_sp = rt / "tts-site-packages"
            if py.is_file() and tts_sp.is_dir():
                return py, py_home, tts_sp
        return None

    def resolve_python(self) -> Optional[Path]:
        candidates = [Path(self.python_bin)]
        res_dir = os.environ.get("JARVIS_RESOURCES_DIR")
        if res_dir:
            candidates.append(Path(res_dir) / "runtime" / "tts-python" / "bin" / "python")
            candidates.append(Path(res_dir) / ".venv-tts" / "bin" / "python")
        # Workspace fallback
        candidates.append(Path(__file__).resolve().parents[2] / ".venv-tts" / "bin" / "python")
        for c in candidates:
            if c.is_file():
                return c
        standalone = self._standalone_tts_paths()
        if standalone is not None:
            return standalone[0]
        return None

    def is_runtime_available(self) -> bool:
        return is_apple_silicon_mlx_supported() and self.resolve_python() is not None

    def _schedule_idle_unload(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
        if self.idle_unload_seconds <= 0:
            return
        timer = threading.Timer(self.idle_unload_seconds, self._on_idle_timeout)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _on_idle_timeout(self) -> None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return
            if time.monotonic() - self._last_used_at >= self.idle_unload_seconds - 1.0:
                try:
                    self._send_locked({"op": "unload"}, timeout=5.0)
                    self._active_engine = None
                    logger.info("Unloaded idle neural TTS model to preserve unified memory.")
                except Exception:
                    self._kill_locked()

    def _ensure_proc_locked(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        py = self.resolve_python()
        if py is None:
            raise RuntimeError("Isolated .venv-tts runtime is not installed.")
        repo_root = Path(__file__).resolve().parents[2]
        worker_script = Path(__file__).resolve().with_name("tts_worker.py")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        standalone = self._standalone_tts_paths()
        if standalone is not None and py == standalone[0]:
            env["PYTHONHOME"] = str(standalone[1])
            env["PYTHONPATH"] = f"{standalone[2]}{os.pathsep}{repo_root}"
            env["PYTHONNOUSERSITE"] = "1"
        else:
            env.pop("PYTHONHOME", None)
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
        self._proc = subprocess.Popen(
            [str(py), str(worker_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        return self._proc

    def _send_locked(self, payload: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        proc = self._ensure_proc_locked()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps(payload) + "\n")
        proc.stdin.flush()

        result_box: Dict[str, Any] = {}
        err_box: List[BaseException] = []

        def _reader() -> None:
            try:
                line = proc.stdout.readline()  # type: ignore[union-attr]
                if not line:
                    err_box.append(RuntimeError("TTS worker exited unexpectedly."))
                    return
                result_box.update(json.loads(line))
            except Exception as exc:
                err_box.append(exc)

        t = threading.Thread(target=_reader, daemon=True)
        t.start()
        t.join(timeout=timeout or self.request_timeout_seconds)
        if t.is_alive():
            self._kill_locked()
            raise TimeoutError(f"TTS worker timed out after {timeout or self.request_timeout_seconds:.1f}s")
        if err_box:
            raise RuntimeError(str(err_box[0]))
        if not result_box.get("ok"):
            raise RuntimeError(str(result_box.get("error", "Unknown TTS worker error")))
        self._last_rss_mb = float(result_box.get("rss_mb", self._last_rss_mb) or 0.0)
        return result_box

    def _kill_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self._active_engine = None

    def load_model(self, engine: str, model_path: str) -> Dict[str, Any]:
        with self._lock:
            res = self._send_locked({"op": "load", "engine": engine, "model_path": model_path}, timeout=45.0)
            self._active_engine = engine
            self._last_used_at = time.monotonic()
            self._last_error = None
            self._schedule_idle_unload()
            return res

    def synthesize(self, req: Dict[str, Any]) -> Tuple[np.ndarray, int, float]:
        with self._lock:
            res = self._send_locked({"op": "synthesize", **req}, timeout=self.request_timeout_seconds)
            self._active_engine = str(req["engine"])
            self._last_used_at = time.monotonic()
            self._last_error = None
            self._schedule_idle_unload()

        wav_path = Path(str(res["wav_path"]))
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            return pcm, int(sr), float(res.get("synth_ms", 0.0))
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except Exception:
                pass

    def cancel(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                # Killing an in-flight synthesis worker unblocks cancellation cleanly; it respawns lazily next turn
                self._kill_locked()

    def release_memory(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._send_locked({"op": "unload"}, timeout=5.0)
                    self._active_engine = None
                    return
                except Exception:
                    pass
            self._kill_locked()

    def shutdown(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._send_locked({"op": "shutdown"}, timeout=3.0)
                except Exception:
                    pass
            self._kill_locked()

    def health(self) -> Dict[str, Any]:
        return {
            "runtime_available": self.is_runtime_available(),
            "running": self._proc is not None and self._proc.poll() is None,
            "active_engine": self._active_engine,
            "rss_mb": self._last_rss_mb,
            "last_error": self._last_error,
        }


class Qwen3TTSProvider(BaseTTSProvider):
    """Primary natural/expressive English TTS backed by Qwen3-TTS-12Hz-0.6B-CustomVoice (MLX)."""

    name = "qwen3-tts"

    def __init__(
        self,
        worker: IsolatedTTSWorkerClient,
        model_path: str = "models/tts/qwen3-tts-0.6b-customvoice-8bit",
    ) -> None:
        super().__init__()
        self.worker = worker
        self.model_path = Path(model_path)

    def _resolved_model_dir(self) -> Optional[Path]:
        if self.model_path.exists():
            return self.model_path
        alt = Path(__file__).resolve().parents[2] / self.model_path
        if alt.exists():
            return alt
        return None

    def is_available(self) -> bool:
        return is_apple_silicon_mlx_supported() and self.worker.is_runtime_available() and self._resolved_model_dir() is not None

    def supports_language(self, lang: str) -> bool:
        return lang.strip().lower() in {"en", "en-gb", "en-us", "zh", "ja", "ko", "de", "fr", "es"}

    def available_speakers(self) -> List[str]:
        return [s["id"] for s in QWEN3_TTS_SPEAKERS]

    def load(self) -> None:
        mdir = self._resolved_model_dir()
        if mdir is None:
            raise RuntimeError(f"Qwen3-TTS model not found at {self.model_path}")
        try:
            self.worker.load_model(self.name, str(mdir))
            self._loaded = True
            self._last_error = None
        except Exception as exc:
            self._last_error = str(exc)
            self._loaded = False
            raise

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float,
        volume: float,
        directive: Optional[ExpressionDirective] = None,
        personality_id: str = "jarvis",
    ) -> Tuple[np.ndarray, int]:
        mdir = self._resolved_model_dir()
        if mdir is None:
            raise RuntimeError(f"Qwen3-TTS model missing: {self.model_path}")
        speaker = resolve_qwen_speaker(voice, personality_id=personality_id)
        d = directive or build_expression_directive(text, personality_id=personality_id)
        eff_speed = max(0.7, min(1.6, float(speed) * d.speed_multiplier))
        try:
            wav, sr, _ms = self.worker.synthesize(
                {
                    "engine": self.name,
                    "model_path": str(mdir),
                    "text": text,
                    "voice": speaker,
                    "lang_code": "en",
                    "speed": eff_speed,
                    "volume": volume,
                    "instruct": d.qwen_instruct,
                }
            )
            self._loaded = True
            self._last_error = None
            return wav, sr
        except Exception as exc:
            self._last_error = str(exc)
            raise

    def cancel(self) -> None:
        self.worker.cancel()

    def release_memory(self) -> None:
        if self.worker._active_engine == self.name:
            self.worker.release_memory()
        self._loaded = False


class ChatterboxMultilingualProvider(BaseTTSProvider):
    """Multilingual expressive Hindi/Hinglish/English TTS backed by ResembleAI Chatterbox v3 MLX."""

    name = "chatterbox"

    def __init__(
        self,
        worker: IsolatedTTSWorkerClient,
        model_path: str = "models/tts/chatterbox-multilingual-v3-8bit",
        refs_dir: str = "data/tts_refs",
        kokoro_provider: Optional["KokoroTTSProvider"] = None,
    ) -> None:
        super().__init__()
        self.worker = worker
        self.model_path = Path(model_path)
        self.refs_dir = Path(refs_dir)
        self.kokoro_provider = kokoro_provider

    def _resolved_model_dir(self) -> Optional[Path]:
        if self.model_path.exists() and (self.model_path / "config.json").is_file():
            return self.model_path
        alt = Path(__file__).resolve().parents[2] / self.model_path
        if alt.exists() and (alt / "config.json").is_file():
            return alt
        return None

    def is_available(self) -> bool:
        return is_apple_silicon_mlx_supported() and self.worker.is_runtime_available() and self._resolved_model_dir() is not None

    def supports_language(self, lang: str) -> bool:
        return lang.strip().lower() in {"en", "hi", "hinglish", "hi-in"}

    def available_speakers(self) -> List[str]:
        return ["jarvis", "friday"]

    def _ensure_personality_ref_audio(self, personality_id: str) -> Optional[Path]:
        """Generate clean non-copyrighted synthetic personality reference clips via Kokoro once."""
        pid = "friday" if personality_id.strip().lower() == "friday" else "jarvis"
        self.refs_dir.mkdir(parents=True, exist_ok=True)
        ref_path = self.refs_dir / f"{pid}_ref.wav"
        if ref_path.is_file() and ref_path.stat().st_size > 8000:
            return ref_path
        if self.kokoro_provider is None or not self.kokoro_provider.is_available():
            return None
        try:
            voice_id = "af_heart" if pid == "friday" else "bm_george"
            sample_text = (
                "Hello! Everything looks great and I am ready to help you right away."
                if pid == "friday"
                else "Good afternoon, Sir. All systems are online and operating within normal parameters."
            )
            samples, sr = self.kokoro_provider.synthesize(
                sample_text,
                voice=voice_id,
                language="en",
                speed=1.0,
                volume=0.95,
                personality_id=pid,
            )
            if samples.size == 0:
                return None
            pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
            with wave.open(str(ref_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm16.tobytes())
            return ref_path
        except Exception as exc:
            logger.debug("Could not generate synthetic reference audio for %s: %s", pid, exc)
            return None

    def load(self) -> None:
        mdir = self._resolved_model_dir()
        if mdir is None:
            raise RuntimeError(f"Chatterbox Multilingual model not found at {self.model_path}")
        try:
            self.worker.load_model(self.name, str(mdir))
            self._loaded = True
            self._last_error = None
        except Exception as exc:
            self._last_error = str(exc)
            self._loaded = False
            raise

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float,
        volume: float,
        directive: Optional[ExpressionDirective] = None,
        personality_id: str = "jarvis",
    ) -> Tuple[np.ndarray, int]:
        mdir = self._resolved_model_dir()
        if mdir is None:
            raise RuntimeError(f"Chatterbox Multilingual model missing: {self.model_path}")
        d = directive or build_expression_directive(text, personality_id=personality_id)
        ref_path = self._ensure_personality_ref_audio(personality_id)
        lang_code = "hi" if d.language in ("hi", "hinglish") or language.startswith("hi") else "en"
        try:
            wav, sr, _ms = self.worker.synthesize(
                {
                    "engine": self.name,
                    "model_path": str(mdir),
                    "text": text,
                    "lang_code": lang_code,
                    "exaggeration": d.exaggeration,
                    "cfg_weight": d.cfg_weight,
                    "speed": float(speed),
                    "volume": volume,
                    "ref_audio": str(ref_path) if ref_path else None,
                }
            )
            self._loaded = True
            self._last_error = None
            return wav, sr
        except Exception as exc:
            self._last_error = str(exc)
            raise

    def cancel(self) -> None:
        self.worker.cancel()

    def release_memory(self) -> None:
        if self.worker._active_engine == self.name:
            self.worker.release_memory()
        self._loaded = False


class KokoroTTSProvider(BaseTTSProvider):
    """Lightweight fast local ONNX TTS provider (English + built-in Hindi voices)."""

    name = "kokoro-82m"

    def __init__(
        self,
        model_path: str = "models/kokoro/kokoro-v1.0.onnx",
        voices_path: str = "models/kokoro/voices-v1.0.bin",
    ) -> None:
        super().__init__()
        self.model_path = Path(model_path)
        self.voices_path = Path(voices_path)
        self._kokoro = None

    def is_available(self) -> bool:
        return self.model_path.is_file() and self.voices_path.is_file()

    def supports_language(self, lang: str) -> bool:
        return lang.strip().lower() in {"en", "en-gb", "en-us", "hi", "hinglish", "hi-in"}

    def available_speakers(self) -> List[str]:
        return [
            "bm_george", "bm_daniel", "bm_fable", "bm_lewis",
            "bf_emma", "bf_isabella", "af_heart", "af_bella",
            "af_sarah", "af_nova", "am_adam", "am_michael",
            "hm_omega", "hm_psi", "hf_alpha", "hf_beta",
        ]

    def load(self) -> None:
        if self._kokoro is not None:
            self._loaded = True
            return
        if not self.is_available():
            raise RuntimeError("Kokoro-82M model files missing.")
        from kokoro_onnx import Kokoro

        self._kokoro = Kokoro(str(self.model_path), str(self.voices_path))
        self._loaded = True
        self._last_error = None
        logger.info("Kokoro-82M TTS initialized.")

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float,
        volume: float,
        directive: Optional[ExpressionDirective] = None,
        personality_id: str = "jarvis",
    ) -> Tuple[np.ndarray, int]:
        if self._kokoro is None:
            self.load()
        assert self._kokoro is not None
        # Switch cleanly to built-in Kokoro Hindi speaker if text is Hindi/Hinglish and current voice is English
        voice_id = resolve_kokoro_voice(voice)
        eff_lang = directive.language if directive else language
        if eff_lang in ("hi", "hinglish") and not voice_id.startswith("h"):
            voice_id = "hf_alpha" if personality_id.strip().lower() == "friday" else "hm_omega"
        lang = resolve_kokoro_lang(language, voice_id)
        try:
            samples, sample_rate = self._kokoro.create(
                text,
                voice=voice_id,
                speed=float(speed),
                lang=lang,
            )
            arr = np.asarray(samples, dtype=np.float32)
            if volume < 0.999:
                arr = arr * float(volume)
            return arr, int(sample_rate)
        except Exception as exc:
            self._last_error = str(exc)
            raise

    def release_memory(self) -> None:
        self._kokoro = None
        self._loaded = False


class MacOSSayTTSProvider(BaseTTSProvider):
    """Final native macOS `say` speech fallback."""

    name = "macos-say"

    def is_available(self) -> bool:
        return sys.platform == "darwin" and shutil.which("say") is not None

    def supports_language(self, lang: str) -> bool:
        return True

    def available_speakers(self) -> List[str]:
        return ["Daniel", "Samantha", "Alex", "Serena", "Neel", "Lekha"]

    def load(self) -> None:
        if not self.is_available():
            raise RuntimeError("macOS `say` binary not found.")
        self._loaded = True

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float,
        volume: float,
        directive: Optional[ExpressionDirective] = None,
        personality_id: str = "jarvis",
    ) -> Tuple[np.ndarray, int]:
        if not self.is_available():
            raise RuntimeError("macOS `say` is unavailable.")
        fb_voice = voice if voice in {"Daniel", "Samantha", "Alex", "Serena", "Neel", "Lekha"} else (
            "Samantha" if personality_id.strip().lower() == "friday" else "Daniel"
        )
        rate_wpm = max(110, min(320, int(185 * float(speed))))
        fd, tmp_wav = tempfile.mkstemp(prefix="jarvis_say_", suffix=".wav")
        os.close(fd)
        try:
            cmd = ["say", "-v", fb_voice, "-r", str(rate_wpm), "-o", tmp_wav, "--data-format=LEI16@24000", text]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"macOS `say` failed: {proc.stderr.strip()}")
            with wave.open(tmp_wav, "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            if volume < 0.999:
                pcm = pcm * float(volume)
            return pcm, int(sr)
        finally:
            if os.path.exists(tmp_wav):
                os.unlink(tmp_wav)


class WindowsSapiTTSProvider(BaseTTSProvider):
    """Offline native Windows SAPI5 fallback (zero cloud dependencies, Windows-only)."""

    name = "windows-sapi"

    def is_available(self) -> bool:
        return sys.platform == "win32"

    def supports_language(self, lang: str) -> bool:
        return lang.strip().lower() in {"en", "en-gb", "en-us", "hi", "hinglish"}

    def available_speakers(self) -> List[str]:
        return ["Microsoft George", "Microsoft Hazel", "Microsoft Zira", "Microsoft David", "System Default"]

    def load(self) -> None:
        if not self.is_available():
            raise RuntimeError("Windows SAPI TTS is only available on Windows.")
        self._loaded = True

    def _select_voice_hint(self, voice: str, personality_id: str) -> str:
        low = (voice or "").lower()
        if any(k in low for k in ("female", "friday", "hazel", "zira", "samantha")):
            return "female"
        if any(k in low for k in ("male", "jarvis", "george", "daniel", "david")):
            return "male"
        return "female" if personality_id.strip().lower() == "friday" else "male"

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float,
        volume: float,
        directive: Optional[ExpressionDirective] = None,
        personality_id: str = "jarvis",
    ) -> Tuple[np.ndarray, int]:
        if not self.is_available():
            raise RuntimeError("Windows SAPI TTS is unavailable on this platform.")
        gender_hint = self._select_voice_hint(voice, personality_id)
        rate_sapi = max(-6, min(6, int(round((float(speed) - 1.0) * 6.0))))
        vol_sapi = max(0, min(100, int(round(float(volume) * 100.0))))
        fd, tmp_wav = tempfile.mkstemp(prefix="jarvis_sapi_", suffix=".wav")
        os.close(fd)
        try:
            try:
                import win32com.client  # type: ignore

                sp = win32com.client.Dispatch("SAPI.SpVoice")
                sp.Rate = rate_sapi
                sp.Volume = vol_sapi
                stream = win32com.client.Dispatch("SAPI.SpFileStream")
                stream.Open(tmp_wav, 3)
                sp.AudioOutputStream = stream
                sp.Speak(text)
                stream.Close()
            except ImportError:
                ps = shutil.which("powershell.exe") or shutil.which("powershell")
                if not ps:
                    raise RuntimeError("Neither win32com nor PowerShell SAPI is available on Windows.")
                escaped_text = text.replace("'", "''")
                escaped_wav = tmp_wav.replace("'", "''")
                ps_script = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.Rate = {rate_sapi}; $s.Volume = {vol_sapi}; "
                    f"try {{ $s.SelectVoiceByHints('{gender_hint}') }} catch {{}}; "
                    f"$s.SetOutputToWaveFile('{escaped_wav}'); "
                    f"$s.Speak('{escaped_text}'); "
                    "$s.Dispose()"
                )
                proc = subprocess.run([ps, "-NoProfile", "-Command", ps_script], capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(f"Windows System.Speech synthesis failed: {proc.stderr.strip()}")
            with wave.open(tmp_wav, "rb") as wf:
                sr = wf.getframerate()
                ch = max(1, wf.getnchannels())
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1 and pcm.size >= ch:
                    pcm = pcm.reshape(-1, ch).mean(axis=1)
            return pcm, int(sr)
        finally:
            if os.path.exists(tmp_wav):
                os.unlink(tmp_wav)


class LinuxEspeakTTSProvider(BaseTTSProvider):
    """Offline Linux eSpeak NG / eSpeak fallback when Kokoro-82M is unavailable."""

    name = "linux-espeak"

    def _binary(self) -> Optional[str]:
        if not sys.platform.startswith("linux"):
            return None
        return shutil.which("espeak-ng") or shutil.which("espeak")

    def is_available(self) -> bool:
        return self._binary() is not None

    def supports_language(self, lang: str) -> bool:
        return lang.strip().lower() in {"en", "en-gb", "en-us", "hi", "hinglish"}

    def available_speakers(self) -> List[str]:
        return ["en-gb", "en-us", "hi"]

    def load(self) -> None:
        if not self.is_available():
            raise RuntimeError("Linux eSpeak fallback requires espeak-ng or espeak.")
        self._loaded = True

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str,
        speed: float,
        volume: float,
        directive: Optional[ExpressionDirective] = None,
        personality_id: str = "jarvis",
    ) -> Tuple[np.ndarray, int]:
        binary = self._binary()
        if not binary:
            raise RuntimeError("Linux eSpeak fallback is unavailable on this platform.")
        wpm = max(95, min(280, int(round(165 * float(speed)))))
        lang_code = "hi" if (directive and directive.language == "hi") or language.startswith("hi") else "en-gb"
        fd, tmp_wav = tempfile.mkstemp(prefix="jarvis_espeak_", suffix=".wav")
        os.close(fd)
        try:
            proc = subprocess.run(
                [binary, "-v", lang_code, "-s", str(wpm), "-w", tmp_wav, text],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Linux eSpeak failed: {proc.stderr.strip()}")
            with wave.open(tmp_wav, "rb") as wf:
                sr = wf.getframerate()
                ch = max(1, wf.getnchannels())
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1 and pcm.size >= ch:
                    pcm = pcm.reshape(-1, ch).mean(axis=1)
            gain = max(0.0, min(1.5, float(volume)))
            if gain != 1.0:
                pcm = np.clip(pcm * gain, -1.0, 1.0).astype(np.float32)
            return pcm, int(sr)
        finally:
            if os.path.exists(tmp_wav):
                os.unlink(tmp_wav)


class VoiceSynthesizer:
    """Orchestrates Qwen3-TTS, Chatterbox, portable Kokoro-82M, and native OS fallbacks."""

    def __init__(
        self,
        kokoro_model_path: str = "models/kokoro/kokoro-v1.0.onnx",
        kokoro_voices_path: str = "models/kokoro/voices-v1.0.bin",
        voice: str = "British male",
        language: str = "en",
        speaking_speed: float = 1.0,
        voice_override: Optional[str] = None,
        macos_fallback_voice: str = "Daniel",
        tts_engine: str = "auto",
        performance_mode: str = "balanced",
        expression_intensity: float = 0.55,
        natural_expressions: bool = True,
        auto_language_detection: bool = True,
        qwen3_tts_model_path: str = "models/tts/qwen3-tts-0.6b-customvoice-8bit",
        chatterbox_model_path: str = "models/tts/chatterbox-multilingual-v3-8bit",
        tts_worker_python: str = ".venv-tts/bin/python",
        tts_idle_unload_seconds: float = 180.0,
        tts_refs_dir: str = "data/tts_refs",
    ) -> None:
        self.kokoro_model_path = Path(kokoro_model_path)
        self.kokoro_voices_path = Path(kokoro_voices_path)
        self.voice = voice
        self.language = language
        self.speaking_speed = speaking_speed
        self.voice_override = voice_override
        self.macos_fallback_voice = macos_fallback_voice
        self.output_volume: float = 1.0
        self.personality_id: str = "jarvis"

        # Phase 9.12 options
        self.tts_engine: str = tts_engine  # auto | qwen3-tts | chatterbox | kokoro | macos
        self.performance_mode: str = performance_mode  # balanced | max_quality | low_latency | low_memory
        self.expression_intensity: float = float(expression_intensity)
        self.natural_expressions: bool = bool(natural_expressions)
        self.auto_language_detection: bool = bool(auto_language_detection)

        self._worker = IsolatedTTSWorkerClient(
            python_bin=tts_worker_python,
            idle_unload_seconds=tts_idle_unload_seconds,
        )
        self.kokoro_provider = KokoroTTSProvider(str(self.kokoro_model_path), str(self.kokoro_voices_path))
        self.macos_provider = MacOSSayTTSProvider()
        self.windows_provider = WindowsSapiTTSProvider()
        self.linux_provider = LinuxEspeakTTSProvider()
        self.qwen_provider = Qwen3TTSProvider(self._worker, model_path=qwen3_tts_model_path)
        self.chatterbox_provider = ChatterboxMultilingualProvider(
            self._worker,
            model_path=chatterbox_model_path,
            refs_dir=tts_refs_dir,
            kokoro_provider=self.kokoro_provider,
        )
        self._providers: Dict[str, BaseTTSProvider] = {
            "qwen3-tts": self.qwen_provider,
            "chatterbox": self.chatterbox_provider,
            "kokoro": self.kokoro_provider,
            "kokoro-82m": self.kokoro_provider,
            "macos": self.macos_provider,
            "macos-say": self.macos_provider,
            "windows-sapi": self.windows_provider,
            "sapi": self.windows_provider,
            "linux-espeak": self.linux_provider,
            "espeak": self.linux_provider,
        }
        self._cue_manager = ConversationalCueManager()
        self._disabled_until: Dict[str, float] = {}

        # Backward-compatible attributes inspected by callers/tests
        self._kokoro = None
        self._backend: Optional[str] = None
        self._last_used_engine: Optional[str] = None

    @property
    def backend_name(self) -> str:
        if self._last_used_engine:
            return self._last_used_engine
        if self._backend is None:
            self._init_backend()
        return self._backend or "unavailable"

    def set_output_volume(self, volume: float) -> None:
        self.output_volume = max(0.0, min(1.0, float(volume)))

    def configure_voice(
        self,
        voice: str,
        language: str = "en",
        speaking_speed: float = 1.0,
        personality_id: Optional[str] = None,
    ) -> None:
        """Update voice profile, language, and speaking speed at runtime."""
        self.voice = voice
        self.language = language
        self.speaking_speed = float(speaking_speed)
        if personality_id:
            self.personality_id = personality_id.strip().lower()

    def configure_speech_options(
        self,
        *,
        tts_engine: Optional[str] = None,
        performance_mode: Optional[str] = None,
        expression_intensity: Optional[float] = None,
        natural_expressions: Optional[bool] = None,
        auto_language_detection: Optional[bool] = None,
    ) -> None:
        if tts_engine is not None:
            self.tts_engine = tts_engine.strip().lower()
        if performance_mode is not None:
            self.performance_mode = performance_mode.strip().lower()
            if self.performance_mode == "low_memory":
                self._worker.idle_unload_seconds = 30.0
            elif self.performance_mode == "low_latency":
                self._worker.idle_unload_seconds = 60.0
            else:
                self._worker.idle_unload_seconds = 180.0
        if expression_intensity is not None:
            self.expression_intensity = max(0.0, min(1.0, float(expression_intensity)))
        if natural_expressions is not None:
            self.natural_expressions = bool(natural_expressions)
        if auto_language_detection is not None:
            self.auto_language_detection = bool(auto_language_detection)

    def _native_os_fallback_providers(self) -> List[BaseTTSProvider]:
        if sys.platform == "darwin":
            return [self.macos_provider]
        if sys.platform == "win32":
            return [self.windows_provider]
        if sys.platform.startswith("linux"):
            return [self.linux_provider]
        return []

    def _init_backend(self) -> None:
        if self.kokoro_provider.is_available():
            try:
                self.kokoro_provider.load()
                self._kokoro = self.kokoro_provider._kokoro
                self._backend = "kokoro-82m"
                return
            except Exception as exc:
                logger.warning("Kokoro-82M init failed (%s); falling back.", exc)
        if self.macos_provider.is_available():
            self._backend = "macos-say"
        elif self.windows_provider.is_available():
            self._backend = "windows-sapi"
        elif self.linux_provider.is_available():
            self._backend = "linux-espeak"
        else:
            self._backend = "unavailable"

    def _select_candidate_chain(self, directive: ExpressionDirective) -> List[BaseTTSProvider]:
        """Select ordered list of TTS providers with safe fallbacks for OS, language & performance."""
        now = time.monotonic()

        def _ready(p: BaseTTSProvider) -> bool:
            until = self._disabled_until.get(p.name, 0.0)
            return p.is_available() and now >= until

        req = self.tts_engine.strip().lower()
        perf = self.performance_mode.strip().lower()
        native_fb = [p for p in self._native_os_fallback_providers() if p.is_available()]

        if req in ("macos", "macos-say"):
            return [self.macos_provider] if self.macos_provider.is_available() else (
                [p for p in (self.kokoro_provider, *native_fb) if _ready(p)] or native_fb
            )

        if req in ("windows-sapi", "sapi"):
            return [self.windows_provider] if self.windows_provider.is_available() else (
                [p for p in (self.kokoro_provider, *native_fb) if _ready(p)] or native_fb
            )

        if req in ("kokoro", "kokoro-82m"):
            return [p for p in (self.kokoro_provider, *native_fb) if _ready(p)] or native_fb or [self.kokoro_provider]

        if req == "qwen3-tts":
            order: List[BaseTTSProvider] = [self.qwen_provider, self.kokoro_provider, *native_fb]
            if directive.language in ("hi", "hinglish") and _ready(self.chatterbox_provider):
                # Qwen3-TTS 0.6B does not officially support Hindi; fall back cleanly to Chatterbox/Kokoro
                order = [self.chatterbox_provider, self.kokoro_provider, *native_fb]
            return [p for p in order if _ready(p)] or native_fb or [self.kokoro_provider]

        if req in ("chatterbox", "chatterbox-multilingual"):
            return [
                p for p in (self.chatterbox_provider, self.kokoro_provider, *native_fb) if _ready(p)
            ] or native_fb or [self.kokoro_provider]

        # Automatic selection: respect platform availability, performance mode & language
        if perf in ("low_latency", "low_memory"):
            return [p for p in (self.kokoro_provider, *native_fb) if _ready(p)] or native_fb or [self.kokoro_provider]

        if directive.language in ("hi", "hinglish"):
            # Hindi & Hinglish -> Chatterbox Multilingual when available (Apple Silicon), else Kokoro Hindi -> native fallback
            candidates: List[BaseTTSProvider] = [self.chatterbox_provider, self.kokoro_provider, *native_fb]
        else:
            # English -> Qwen3-TTS primary on Apple Silicon, portable Kokoro-82M primary on Windows/Linux -> native fallback
            candidates = [self.qwen_provider, self.kokoro_provider, *native_fb]

        return [p for p in candidates if _ready(p)] or native_fb or [self.kokoro_provider]

    def maybe_build_spoken_text(
        self,
        sentence: str,
        *,
        is_first_sentence: bool = False,
        is_local_greeting: bool = False,
    ) -> str:
        """Optionally prepend a sparing natural cue for speech only (never mutates chat history)."""
        lang = detect_speech_language(
            sentence,
            auto_detect=self.auto_language_detection,
            fallback=self.language,
        )
        cue = self._cue_manager.maybe_prefix_cue(
            sentence,
            personality_id=self.personality_id,
            enabled=self.natural_expressions,
            is_first_sentence=is_first_sentence,
            is_local_greeting=is_local_greeting,
            language=lang,
        )
        return f"{cue} {sentence}".strip() if cue else sentence

    def synthesize_with_details(self, text: str) -> SpeechResult:
        """Synthesize text using selected engine with automatic health-aware fallback."""
        cleaned = text.strip()
        if not cleaned:
            return SpeechResult(np.zeros(0, dtype=np.float32), 24000, "none", 0.0)

        directive = build_expression_directive(
            cleaned,
            personality_id=self.personality_id,
            intensity=self.expression_intensity,
            auto_language=self.auto_language_detection,
            fallback_language=self.language,
        )
        candidates = self._select_candidate_chain(directive)
        last_exc: Optional[Exception] = None

        for provider in candidates:
            t0 = time.perf_counter()
            try:
                voice_arg = self.voice_override or self.voice
                samples, sr = provider.synthesize(
                    cleaned,
                    voice=voice_arg,
                    language=directive.language,
                    speed=self.speaking_speed,
                    volume=self.output_volume,
                    directive=directive,
                    personality_id=self.personality_id,
                )
                if samples.size > 0:
                    self._last_used_engine = provider.name
                    self._backend = provider.name
                    if self.performance_mode == "low_memory" and provider.name in ("qwen3-tts", "chatterbox"):
                        provider.release_memory()
                    return SpeechResult(
                        samples=samples,
                        sample_rate=sr,
                        engine=provider.name,
                        synth_ms=round((time.perf_counter() - t0) * 1000, 1),
                    )
            except Exception as exc:
                last_exc = exc
                logger.warning("TTS provider '%s' failed (%s); falling back.", provider.name, exc)
                provider.release_memory()
                # Cool down broken neural engine briefly so subsequent sentences don't stall repeatedly
                if provider.name in ("qwen3-tts", "chatterbox"):
                    self._disabled_until[provider.name] = time.monotonic() + 30.0

        raise RuntimeError(f"All TTS engines failed: {last_exc}")

    def synthesize(self, text: str) -> Tuple[np.ndarray, int]:
        """Synthesize text into (float32 mono samples, sample_rate)."""
        res = self.synthesize_with_details(text)
        return res.samples, res.sample_rate

    def _synthesize_macos_say(self, text: str) -> Tuple[np.ndarray, int]:
        """Legacy helper preserved for compatibility."""
        return self.macos_provider.synthesize(
            text,
            voice=self.macos_fallback_voice,
            language=self.language,
            speed=self.speaking_speed,
            volume=self.output_volume,
            personality_id=self.personality_id,
        )

    def warm_up_background(self) -> None:
        """Warm up the preferred lightweight or active engine off the calling thread."""
        def _run() -> None:
            try:
                self._init_backend()
                if self.tts_engine in ("qwen3-tts", "auto") and self.performance_mode in ("balanced", "max_quality"):
                    if self.qwen_provider.is_available():
                        self.qwen_provider.load()
            except Exception as exc:
                logger.debug("TTS warm-up skipped/failed: %s", exc)

        t = threading.Thread(target=_run, daemon=True)
        t.start()

    def get_engine_status(self) -> Dict[str, Any]:
        return {
            "configured_engine": self.tts_engine,
            "performance_mode": self.performance_mode,
            "active_engine": self._last_used_engine or self.backend_name,
            "apple_silicon_mlx": is_apple_silicon_mlx_supported(),
            "engines": {
                "qwen3-tts": self.qwen_provider.health(),
                "chatterbox": self.chatterbox_provider.health(),
                "kokoro": self.kokoro_provider.health(),
                "macos": self.macos_provider.health(),
                "windows-sapi": self.windows_provider.health(),
                "linux-espeak": self.linux_provider.health(),
            },
            "worker": self._worker.health(),
        }

    def release_memory(self) -> None:
        self._worker.release_memory()

    def cancel(self) -> None:
        self.qwen_provider.cancel()
        self.chatterbox_provider.cancel()

    async def speak(self, text: str) -> None:
        """Synthesize and play speech via sounddevice (implements `SpeechOutput` protocol)."""
        samples, sample_rate = await asyncio.to_thread(self.synthesize, text)
        if samples.size == 0:
            return
        import sounddevice as sd

        await asyncio.to_thread(sd.play, samples, sample_rate, blocking=True)

    async def stop(self) -> None:
        """Stop ongoing playback and cancel worker synthesis if needed."""
        self.cancel()
        try:
            import sounddevice as sd

            sd.stop()
        except Exception:
            pass

    def shutdown(self) -> None:
        self._worker.shutdown()
