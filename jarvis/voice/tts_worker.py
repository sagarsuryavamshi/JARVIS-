"""Persistent isolated worker process for MLX neural TTS (Qwen3-TTS & Chatterbox Multilingual).

Runs inside the isolated `.venv-tts` environment via stdin/stdout JSON lines so heavy MLX / PyTorch
dependencies never conflict with JARVIS's main Python runtime and never load both models into RAM
simultaneously on 16 GB unified memory Macs.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


def _get_rss_mb() -> float:
    try:
        import resource

        # macOS ru_maxrss is in bytes; convert to MB
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(rss / (1024 * 1024), 1)
    except Exception:
        return 0.0


def _clear_mlx_cache() -> None:
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        elif hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
    except Exception:
        pass
    gc.collect()


class IsolatedTTSWorker:
    """Hosts at most ONE active MLX neural TTS model in memory at a time."""

    def __init__(self) -> None:
        self._active_engine: Optional[str] = None
        self._active_path: Optional[str] = None
        self._model: Any = None
        self._last_used_at: float = 0.0

    def unload(self) -> Dict[str, Any]:
        was = self._active_engine
        self._model = None
        self._active_engine = None
        self._active_path = None
        _clear_mlx_cache()
        return {"ok": True, "unloaded": was, "rss_mb": _get_rss_mb()}

    def load(self, engine: str, model_path: str) -> Dict[str, Any]:
        norm_path = str(Path(model_path).expanduser().resolve())
        if self._model is not None and self._active_engine == engine and self._active_path == norm_path:
            self._last_used_at = time.monotonic()
            return {"ok": True, "engine": engine, "cached": True, "load_ms": 0.0, "rss_mb": _get_rss_mb()}

        if not Path(norm_path).exists():
            return {"ok": False, "error": f"Model directory not found: {norm_path}"}

        # Ensure only one heavy neural TTS model lives in unified memory at once
        if self._model is not None:
            self.unload()

        from mlx_audio.tts.utils import load_model

        t0 = time.perf_counter()
        self._model = load_model(norm_path)
        self._active_engine = engine
        self._active_path = norm_path
        self._last_used_at = time.monotonic()
        load_ms = round((time.perf_counter() - t0) * 1000, 1)

        speakers: list[str] = []
        if hasattr(self._model, "get_supported_speakers"):
            try:
                speakers = list(self._model.get_supported_speakers() or [])
            except Exception:
                speakers = []

        return {
            "ok": True,
            "engine": engine,
            "cached": False,
            "load_ms": load_ms,
            "sample_rate": int(getattr(self._model, "sample_rate", 24000) or 24000),
            "speakers": speakers,
            "rss_mb": _get_rss_mb(),
        }

    def synthesize(self, req: Dict[str, Any]) -> Dict[str, Any]:
        engine = str(req["engine"])
        model_path = str(req["model_path"])
        text = str(req.get("text", "")).strip()
        if not text:
            return {"ok": False, "error": "Empty text"}

        load_res = self.load(engine, model_path)
        if not load_res.get("ok"):
            return load_res

        assert self._model is not None
        speed = float(req.get("speed", 1.0))
        volume = float(req.get("volume", 1.0))
        lang_code = str(req.get("lang_code", "en"))
        voice = req.get("voice")
        instruct = req.get("instruct")
        ref_audio = req.get("ref_audio")
        exaggeration = float(req.get("exaggeration", 0.35))
        cfg_weight = float(req.get("cfg_weight", 0.45))

        t0 = time.perf_counter()
        kwargs: Dict[str, Any] = {"text": text}
        if engine == "qwen3-tts":
            qwen_lang = {
                "en": "English",
                "en-gb": "English",
                "en-us": "English",
                "zh": "Chinese",
                "ja": "Japanese",
                "ko": "Korean",
                "de": "German",
                "fr": "French",
                "es": "Spanish",
            }.get(lang_code.lower(), "English")
            kwargs["voice"] = str(voice or "Ryan")
            kwargs["lang_code"] = qwen_lang
            kwargs["speed"] = speed
            if instruct:
                kwargs["instruct"] = str(instruct)
        elif engine == "chatterbox":
            cb_lang = "hi" if lang_code.lower() in ("hi", "hinglish", "hi-in") else "en"
            kwargs["lang_code"] = cb_lang
            kwargs["exaggeration"] = exaggeration
            kwargs["cfg_weight"] = cfg_weight
            kwargs["speed"] = speed
            kwargs["verbose"] = False
            if ref_audio and Path(str(ref_audio)).is_file():
                kwargs["ref_audio"] = str(ref_audio)
        else:
            return {"ok": False, "error": f"Unknown worker engine: {engine}"}

        chunks = list(self._model.generate(**kwargs))
        if not chunks:
            return {"ok": False, "error": "Model returned no audio frames"}

        parts = []
        sr = int(getattr(chunks[0], "sample_rate", 24000) or 24000)
        for ch in chunks:
            arr = np.asarray(ch.audio, dtype=np.float32).flatten()
            if arr.size > 0:
                parts.append(arr)
        if not parts:
            return {"ok": False, "error": "Empty generated waveform"}

        wav = np.concatenate(parts).astype(np.float32)
        if volume < 0.999:
            wav = wav * max(0.0, volume)
        # Clip safely to [-1.0, 1.0] before 16-bit WAV transfer
        wav = np.clip(wav, -1.0, 1.0)
        pcm16 = (wav * 32767.0).astype(np.int16)

        fd, out_path = tempfile.mkstemp(prefix=f"jarvis_{engine}_", suffix=".wav")
        os.close(fd)
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm16.tobytes())

        self._last_used_at = time.monotonic()
        synth_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "ok": True,
            "engine": engine,
            "wav_path": out_path,
            "sample_rate": sr,
            "num_samples": int(wav.size),
            "synth_ms": synth_ms,
            "load_ms": float(load_res.get("load_ms", 0.0)),
            "rss_mb": _get_rss_mb(),
        }

    def health(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "active_engine": self._active_engine,
            "active_path": self._active_path,
            "rss_mb": _get_rss_mb(),
            "idle_seconds": round(time.monotonic() - self._last_used_at, 1) if self._last_used_at else 0.0,
        }


def main() -> None:
    # Keep sys.stdout strictly reserved for JSON IPC; redirect any library print() calls to stderr.
    ipc_out = sys.stdout
    sys.stdout = sys.stderr
    worker = IsolatedTTSWorker()
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
            op = req.get("op")
            if op == "ping" or op == "health":
                resp = worker.health()
            elif op == "load":
                resp = worker.load(str(req["engine"]), str(req["model_path"]))
            elif op == "synthesize":
                resp = worker.synthesize(req)
            elif op == "unload":
                resp = worker.unload()
            elif op == "shutdown":
                worker.unload()
                ipc_out.write(json.dumps({"ok": True, "shutdown": True}) + "\n")
                ipc_out.flush()
                break
            else:
                resp = {"ok": False, "error": f"Unknown op: {op}"}
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        ipc_out.write(json.dumps(resp) + "\n")
        ipc_out.flush()


if __name__ == "__main__":
    main()
