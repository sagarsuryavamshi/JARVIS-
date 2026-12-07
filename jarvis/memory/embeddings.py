"""Local vector embedding generator using Ollama `nomic-embed-text`."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from jarvis.core.ollama_client import OllamaClient

logger = logging.getLogger("jarvis.memory.embeddings")

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32) if norm > 1e-8 else vec.astype(np.float32)


def _offline_hash_embed(text: str, dim: int = 384) -> np.ndarray:
    """Deterministic local n-gram hash embedding fallback when Ollama is offline."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for idx, tok in enumerate(tokens):
        digest = hashlib.sha256(tok.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) else -1.0
        vec[bucket] += sign
        if idx + 1 < len(tokens):
            bigram = f"{tok}_{tokens[idx + 1]}"
            bd = hashlib.sha256(bigram.encode("utf-8")).digest()
            bb = int.from_bytes(bd[:4], "little") % dim
            bs = 1.0 if (bd[4] & 1) else -1.0
            vec[bb] += 0.7 * bs
    return _l2_normalize(vec)


class LocalEmbedder:
    """Generates L2-normalized local embeddings via Ollama `nomic-embed-text`."""

    def __init__(
        self,
        ollama_client: Optional["OllamaClient"] = None,
        model: str = "nomic-embed-text",
    ) -> None:
        self.ollama = ollama_client
        self.model = model
        self._last_backend = "uninitialized"

    @property
    def backend_name(self) -> str:
        return self._last_backend

    async def embed(self, text: str) -> np.ndarray:
        """Compute L2-normalized float32 embedding for `text`."""
        cleaned = " ".join(text.strip().split())
        if not cleaned:
            return np.zeros(384, dtype=np.float32)

        if self.ollama is not None:
            from jarvis.core.ollama_client import OllamaError

            try:
                raw = await self.ollama.embed(cleaned, model=self.model)
                arr = np.asarray(raw, dtype=np.float32)
                if arr.size > 0:
                    self._last_backend = f"ollama:{self.model}"
                    return _l2_normalize(arr)
            except OllamaError as exc:
                logger.debug("Ollama embed unavailable (%s); using offline hash fallback.", exc)

        self._last_backend = "offline-hash-fallback"
        return _offline_hash_embed(cleaned)
