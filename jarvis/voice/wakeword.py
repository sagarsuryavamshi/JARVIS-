"""Offline multi-keyword wake-word detector powered by Sherpa-ONNX."""

from __future__ import annotations

import logging
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from jarvis.personality.registry import PersonalityProfile

logger = logging.getLogger("jarvis.voice.wakeword")


@dataclass
class WakeWordMatch:
    """Represents a detected wake phrase and its matched personality."""

    personality_id: str
    wake_phrase: str
    keyword: str
    timestamp: float
    pre_captured_command: str = ""


def generate_activation_chime(
    sample_rate: int = 24000,
    is_secondary: bool = False,
) -> np.ndarray:
    """Synthesize a short, pleasant two-tone activation chime locally."""
    dur = 0.085
    t = np.linspace(0.0, dur, int(sample_rate * dur), endpoint=False, dtype=np.float32)
    f1, f2 = (587.33, 880.0) if not is_secondary else (523.25, 783.99)

    env = np.sin(np.pi * t / dur).astype(np.float32)
    tone1 = 0.14 * np.sin(2.0 * np.pi * f1 * t) * env
    tone2 = 0.14 * np.sin(2.0 * np.pi * f2 * t) * env
    gap = np.zeros(int(sample_rate * 0.02), dtype=np.float32)
    return np.concatenate([tone1, gap, tone2]).astype(np.float32)


def generate_standby_chime(sample_rate: int = 24000) -> np.ndarray:
    """Synthesize a gentle descending two-tone cue when returning to standby."""
    dur = 0.08
    t = np.linspace(0.0, dur, int(sample_rate * dur), endpoint=False, dtype=np.float32)
    env = np.sin(np.pi * t / dur).astype(np.float32)
    tone1 = 0.11 * np.sin(2.0 * np.pi * 659.25 * t) * env
    tone2 = 0.11 * np.sin(2.0 * np.pi * 440.0 * t) * env
    gap = np.zeros(int(sample_rate * 0.02), dtype=np.float32)
    return np.concatenate([tone1, gap, tone2]).astype(np.float32)


def generate_thinking_ack_tone(sample_rate: int = 24000, personality_id: str = "jarvis") -> np.ndarray:
    """Synthesize an ultra-soft warm conversational chime while formulating a spoken reply."""
    dur = 0.055
    t = np.linspace(0.0, dur, int(sample_rate * dur), endpoint=False, dtype=np.float32)
    env = np.sin(np.pi * t / dur).astype(np.float32)
    if personality_id.strip().lower() == "friday":
        f1, f2 = 587.33, 783.99  # Warm D5 -> G5
    else:
        f1, f2 = 440.00, 554.37  # Calm A4 -> C#5
    tone1 = 0.065 * (0.85 * np.sin(2.0 * np.pi * f1 * t) + 0.15 * np.sin(4.0 * np.pi * f1 * t)) * env
    tone2 = 0.065 * (0.85 * np.sin(2.0 * np.pi * f2 * t) + 0.15 * np.sin(4.0 * np.pi * f2 * t)) * env
    gap = np.zeros(int(sample_rate * 0.015), dtype=np.float32)
    return np.concatenate([tone1, gap, tone2]).astype(np.float32)


class WakeWordDetector:
    """Simultaneously detects multiple personality wake phrases via Sherpa-ONNX KWS."""

    def __init__(
        self,
        model_dir: str = "models/kws/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01",
        keywords_score: float = 2.2,
        keywords_threshold: float = 0.12,
        num_threads: int = 2,
        cooldown_seconds: float = 2.0,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.keywords_score = keywords_score
        self.keywords_threshold = keywords_threshold
        self.num_threads = num_threads
        self.cooldown_seconds = cooldown_seconds

        self._spotter = None
        self._stream = None
        self._sp = None
        self._keywords_tmp_file: Optional[Path] = None
        self._phrase_to_id: Dict[str, str] = {}
        self._last_trigger_at: float = 0.0

    @property
    def is_available(self) -> bool:
        return self._spotter is not None

    def _resolve_model_files(self) -> Dict[str, Path]:
        files = {
            "tokens": self.model_dir / "tokens.txt",
            "bpe": self.model_dir / "bpe.model",
            "encoder": self.model_dir / "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
            "decoder": self.model_dir / "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
            "joiner": self.model_dir / "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
        }
        missing = [name for name, path in files.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Sherpa-ONNX KWS model files missing in {self.model_dir}: {', '.join(missing)}"
            )
        return files

    def _encode_keywords_file(
        self,
        profiles: List[PersonalityProfile],
        bpe_path: Path,
    ) -> Path:
        import sentencepiece as spm

        if self._sp is None:
            sp = spm.SentencePieceProcessor()
            sp.load(str(bpe_path))
            self._sp = sp

        self._phrase_to_id.clear()
        lines: List[str] = []
        for profile in profiles:
            if not profile.enabled:
                continue
            label = f"@{profile.id}"
            self._phrase_to_id[profile.id] = profile.id
            self._phrase_to_id[label] = profile.id
            for raw_phrase in profile.all_wake_phrases():
                phrase_upper = " ".join(raw_phrase.upper().split())
                pieces = self._sp.encode_as_pieces(phrase_upper)
                if not pieces:
                    continue
                token_line = " ".join(pieces)
                lines.append(f"{token_line} {label}")
                self._phrase_to_id[phrase_upper] = profile.id

        if self._keywords_tmp_file is not None and self._keywords_tmp_file.exists():
            try:
                self._keywords_tmp_file.unlink()
            except OSError:
                pass

        fd, tmp_name = tempfile.mkstemp(prefix="jarvis_kws_", suffix=".txt")
        tmp_path = Path(tmp_name)
        with open(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        self._keywords_tmp_file = tmp_path
        return tmp_path

    def load(self, profiles: List[PersonalityProfile]) -> None:
        """Initialize or reload Sherpa-ONNX KeywordSpotter for all enabled personalities."""
        import sherpa_onnx

        files = self._resolve_model_files()
        keywords_file = self._encode_keywords_file(profiles, files["bpe"])

        self._spotter = sherpa_onnx.KeywordSpotter(
            tokens=str(files["tokens"]),
            encoder=str(files["encoder"]),
            decoder=str(files["decoder"]),
            joiner=str(files["joiner"]),
            keywords_file=str(keywords_file),
            num_threads=self.num_threads,
            sample_rate=16000,
            feature_dim=80,
            keywords_score=self.keywords_score,
            keywords_threshold=self.keywords_threshold,
            provider="cpu",
        )
        self._stream = self._spotter.create_stream()
        enabled_phrases = [
            phrase for p in profiles if p.enabled for phrase in p.all_wake_phrases()
        ]
        logger.info("Sherpa-ONNX KWS loaded for wake phrases: %s", enabled_phrases)

    def reset(self) -> None:
        """Reset the KWS audio stream state."""
        if self._spotter is not None:
            self._stream = self._spotter.create_stream()

    def close(self) -> None:
        """Release temporary keywords file and detector resources."""
        self._spotter = None
        self._stream = None
        if self._keywords_tmp_file is not None and self._keywords_tmp_file.exists():
            try:
                self._keywords_tmp_file.unlink()
            except OSError:
                pass
            self._keywords_tmp_file = None

    def process_frame(self, frame: np.ndarray, sample_rate: int = 16000) -> Optional[WakeWordMatch]:
        """Feed a 16 kHz float32 audio frame and return a WakeWordMatch if triggered."""
        if self._spotter is None or self._stream is None:
            return None

        samples = np.asarray(frame, dtype=np.float32).flatten()
        if samples.size == 0:
            return None

        # Remove DC offset and gently boost quiet laptop-mic input for KWS robustness
        samples = samples - float(np.mean(samples))
        rms = float(np.sqrt(np.mean(samples * samples)))
        if 0.002 < rms < 0.08:
            gain = min(8.0, 0.08 / rms)
            samples = np.clip(samples * gain, -1.0, 1.0)

        self._stream.accept_waveform(sample_rate, samples.tolist())
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)

        result = self._spotter.get_result(self._stream)
        if not result:
            return None

        now = time.monotonic()
        self._spotter.reset_stream(self._stream)

        if (now - self._last_trigger_at) < self.cooldown_seconds:
            return None

        self._last_trigger_at = now
        key = str(result).strip()
        pid = self._phrase_to_id.get(key) or self._phrase_to_id.get(key.upper())
        if pid is None:
            # Strip leading @ if returned directly
            clean_key = key.lstrip("@").strip()
            pid = self._phrase_to_id.get(clean_key, clean_key.lower())

        return WakeWordMatch(
            personality_id=pid,
            wake_phrase=key,
            keyword=key,
            timestamp=now,
        )
