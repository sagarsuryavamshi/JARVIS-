"""Lightweight local Voice Activity Detection using Silero VAD ONNX."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger("jarvis.voice.vad")


class SileroVAD:
    """Silero VAD v5 ONNX runner with automatic RMS energy fallback."""

    CONTEXT_SAMPLES = 64
    CHUNK_SAMPLES = 512
    SAMPLE_RATE = 16000

    def __init__(
        self,
        model_path: str = "models/vad/silero_vad.onnx",
        threshold: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path)
        self.threshold = threshold
        self._session = None
        self._backend: str = "uninitialized"
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
        self._init_model()

    @property
    def backend_name(self) -> str:
        return self._backend

    def _init_model(self) -> None:
        if self.model_path.is_file():
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = 1
                opts.inter_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(self.model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._backend = "silero-vad-onnx"
                logger.info("Silero VAD ONNX loaded from %s.", self.model_path)
                return
            except Exception as exc:
                logger.warning(
                    "Failed to load Silero VAD ONNX (%s); using RMS energy fallback.",
                    exc,
                )
        else:
            logger.warning(
                "Silero VAD model not found at %s; using RMS energy fallback.",
                self.model_path,
            )
        self._backend = "rms-fallback"

    def reset_states(self) -> None:
        """Reset recurrent VAD hidden states between utterances."""
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)

    def speech_probability(self, chunk: np.ndarray) -> float:
        """Return speech probability in [0.0, 1.0] for a 512-sample 16 kHz mono frame."""
        frame = np.asarray(chunk, dtype=np.float32).flatten()
        if frame.size < self.CHUNK_SAMPLES:
            frame = np.pad(frame, (0, self.CHUNK_SAMPLES - frame.size))
        elif frame.size > self.CHUNK_SAMPLES:
            frame = frame[: self.CHUNK_SAMPLES]

        if self._session is None:
            rms = float(np.sqrt(np.mean(frame * frame)))
            return min(1.0, rms / 0.04)

        x = frame.reshape(1, self.CHUNK_SAMPLES)
        x_with_ctx = np.concatenate([self._context, x], axis=1)
        sr = np.array(self.SAMPLE_RATE, dtype=np.int64)

        ort_inputs = {
            "input": x_with_ctx,
            "state": self._state,
            "sr": sr,
        }
        out, new_state = self._session.run(None, ort_inputs)
        self._state = new_state
        self._context = x[:, -self.CONTEXT_SAMPLES :]
        return float(out[0][0])

    def is_speech(self, chunk: np.ndarray, threshold: Optional[float] = None) -> bool:
        """Return True if the frame's speech probability meets or exceeds threshold."""
        thresh = self.threshold if threshold is None else threshold
        return self.speech_probability(chunk) >= thresh
