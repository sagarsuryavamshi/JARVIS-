"""Local speaker verification and owner voiceprint management via Sherpa-ONNX."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np

from jarvis.voice.acoustic import EchoSuppressor, SpectralNoiseSuppressor

logger = logging.getLogger("jarvis.voice.speaker")


@dataclass
class VerificationResult:
    """Outcome of speaker verification at the command-processing boundary."""

    authorized: bool
    score: float
    reason: str
    is_uncertain: bool = False
    overlap_detected: bool = False
    speaker_id: str = "unknown"


class SpeakerVerifier:
    """Extracts 16 kHz speaker embeddings and enforces owner-only voice authentication."""

    def __init__(
        self,
        model_path: str = "models/speaker/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        profile_path: str = "data/speaker_profile.json",
        similarity_threshold: float = 0.52,
        uncertain_margin: float = 0.05,
        overlap_threshold: float = 0.25,
        num_threads: int = 2,
        owner_only_mode: bool = True,
        guest_mode: bool = False,
        strict_enrolled_only: bool = False,
        enable_noise_suppression: bool = True,
        enable_echo_cancellation: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.profile_path = Path(profile_path)
        self.similarity_threshold = similarity_threshold
        self.uncertain_margin = uncertain_margin
        self.overlap_threshold = overlap_threshold
        self.num_threads = num_threads
        self.owner_only_mode = owner_only_mode
        self.guest_mode = guest_mode
        self.strict_enrolled_only = strict_enrolled_only
        self.enable_noise_suppression = enable_noise_suppression
        self.enable_echo_cancellation = enable_echo_cancellation

        self._extractor = None
        self._centroid: Optional[np.ndarray] = None
        self._sample_embeddings: List[np.ndarray] = []
        self._enrolled_at: Optional[str] = None

        self.denoiser = SpectralNoiseSuppressor()
        self.echo_suppressor = EchoSuppressor()
        self._load_profile()

    @property
    def is_enrolled(self) -> bool:
        return self._centroid is not None and len(self._sample_embeddings) > 0

    @property
    def is_model_available(self) -> bool:
        return self.model_path.is_file()

    def _ensure_extractor(self) -> None:
        if self._extractor is not None:
            return
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Speaker embedding model not found at {self.model_path}."
            )
        import sherpa_onnx

        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(self.model_path),
            num_threads=self.num_threads,
            debug=False,
            provider="cpu",
        )
        self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(config)

    def _load_profile(self) -> None:
        if not self.profile_path.is_file():
            return
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            centroid = np.asarray(data["centroid"], dtype=np.float32)
            samples = [np.asarray(v, dtype=np.float32) for v in data.get("samples", [])]
            if centroid.size > 0 and samples:
                self._centroid = self._l2_normalize(centroid)
                self._sample_embeddings = [self._l2_normalize(s) for s in samples]
                self._enrolled_at = data.get("enrolled_at")
                logger.info(
                    "Loaded owner voice profile (%d samples) from %s.",
                    len(self._sample_embeddings),
                    self.profile_path,
                )
        except Exception as exc:
            logger.warning("Failed to load speaker profile %s: %s", self.profile_path, exc)

    def _save_profile(self) -> None:
        if self._centroid is None:
            return
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "speaker_id": "owner",
            "enrolled_at": self._enrolled_at,
            "sample_count": len(self._sample_embeddings),
            "centroid": self._centroid.tolist(),
            "samples": [s.tolist() for s in self._sample_embeddings],
        }
        self.profile_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        try:
            os.chmod(self.profile_path, 0o600)
        except OSError:
            pass

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-8 else vec.astype(np.float32)

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom < 1e-8:
            return 0.0
        return float(np.dot(a, b) / denom)

    def _prepare_audio(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        arr = np.asarray(samples, dtype=np.float32).flatten()
        if sample_rate != 16000 and arr.size > 0:
            target_len = max(1, int(round(arr.shape[0] * (16000.0 / float(sample_rate)))))
            arr = np.interp(
                np.linspace(0.0, 1.0, num=target_len, endpoint=False),
                np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False),
                arr,
            ).astype(np.float32)
        if self.enable_noise_suppression and arr.size >= 512:
            arr = self.denoiser.suppress(arr)
        return arr

    def extract_embedding(self, samples: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
        """Compute L2-normalized speaker embedding for a 16 kHz utterance."""
        self._ensure_extractor()
        assert self._extractor is not None
        prepared = self._prepare_audio(samples, sample_rate=sample_rate)
        stream = self._extractor.create_stream()
        stream.accept_waveform(16000, prepared.tolist())
        stream.input_finished()
        if not self._extractor.is_ready(stream):
            raise ValueError("Audio clip too short to extract speaker embedding.")
        emb = np.asarray(self._extractor.compute(stream), dtype=np.float32)
        return self._l2_normalize(emb)

    def enroll(
        self,
        utterances: List[np.ndarray],
        sample_rate: int = 16000,
        save_raw_consent: bool = False,
        append: bool = False,
    ) -> int:
        """Enroll owner voice from multiple speech samples and persist embeddings locally."""
        embeddings: List[np.ndarray] = list(self._sample_embeddings) if append else []
        for idx, audio in enumerate(utterances):
            emb = self.extract_embedding(audio, sample_rate=sample_rate)
            embeddings.append(emb)
            if save_raw_consent:
                raw_dir = self.profile_path.parent / "enrollment_audio"
                raw_dir.mkdir(parents=True, exist_ok=True)
                np.save(raw_dir / f"sample_{len(embeddings)}.npy", audio)

        if not embeddings:
            raise ValueError("At least one valid speech sample is required for enrollment.")

        centroid = self._l2_normalize(np.mean(np.stack(embeddings, axis=0), axis=0))
        self._sample_embeddings = embeddings
        self._centroid = centroid
        self._enrolled_at = datetime.now(timezone.utc).isoformat()
        self._save_profile()
        return len(embeddings)

    def delete_profile(self) -> bool:
        """Delete the stored owner voiceprint profile."""
        self._centroid = None
        self._sample_embeddings = []
        self._enrolled_at = None
        if self.profile_path.exists():
            self.profile_path.unlink()
            return True
        return False

    def detect_overlap(self, prepared_16k: np.ndarray) -> bool:
        """Detect mixed/overlapping speakers in longer utterances (>= 2.2 s)."""
        if prepared_16k.size < int(2.2 * 16000):
            return False
        mid = prepared_16k.size // 2
        if mid < int(1.0 * 16000):
            return False
        try:
            e1 = self.extract_embedding(prepared_16k[:mid], sample_rate=16000)
            e2 = self.extract_embedding(prepared_16k[mid:], sample_rate=16000)
            consistency = self._cosine_similarity(e1, e2)
            return consistency < self.overlap_threshold
        except Exception:
            return False

    def verify(self, samples: np.ndarray, sample_rate: int = 16000) -> VerificationResult:
        """Verify whether the audio belongs to the enrolled owner."""
        if self.guest_mode or not self.owner_only_mode:
            return VerificationResult(
                authorized=True,
                score=1.0,
                reason="guest_mode",
                speaker_id="guest",
            )

        if not self.is_enrolled:
            if self.strict_enrolled_only:
                return VerificationResult(
                    authorized=False,
                    score=0.0,
                    reason="no_owner_enrolled",
                )
            return VerificationResult(
                authorized=True,
                score=1.0,
                reason="unenrolled_pass",
                speaker_id="owner",
            )

        prepared = self._prepare_audio(samples, sample_rate=sample_rate)

        if self.enable_echo_cancellation and self.echo_suppressor.is_self_echo(prepared):
            return VerificationResult(
                authorized=False,
                score=0.0,
                reason="assistant_self_echo",
            )

        if self.detect_overlap(prepared):
            return VerificationResult(
                authorized=False,
                score=0.0,
                reason="overlapping_speakers",
                overlap_detected=True,
            )

        try:
            emb = self.extract_embedding(prepared, sample_rate=16000)
        except Exception as exc:
            return VerificationResult(
                authorized=False,
                score=0.0,
                reason=f"embedding_error: {exc}",
                is_uncertain=True,
            )

        assert self._centroid is not None
        centroid_score = self._cosine_similarity(emb, self._centroid)
        best_sample = max(self._cosine_similarity(emb, s) for s in self._sample_embeddings)
        score = max(centroid_score, best_sample)

        if score >= self.similarity_threshold:
            return VerificationResult(
                authorized=True,
                score=score,
                reason="owner_verified",
                speaker_id="owner",
            )

        uncertain_floor = max(0.0, self.similarity_threshold - self.uncertain_margin)
        is_uncertain = score >= uncertain_floor
        return VerificationResult(
            authorized=False,
            score=score,
            reason="uncertain_match" if is_uncertain else "unknown_speaker",
            is_uncertain=is_uncertain,
        )
