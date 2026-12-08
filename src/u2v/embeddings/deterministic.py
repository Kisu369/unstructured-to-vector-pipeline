"""Fast deterministic offline embedder using feature hashing over word/char n-grams."""

from __future__ import annotations

import hashlib
import re
from typing import Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DeterministicEmbedder:
    """Zero-network deterministic embedder for tests and offline verification."""

    def __init__(self, dimensions: int = 384) -> None:
        self._dimensions = dimensions
        self._model_name = f"deterministic-hash-{dimensions}d"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model_name

    def _encode_one(self, text: str) -> list[float]:
        vec = np.zeros(self._dimensions, dtype=np.float32)
        tokens = _TOKEN_RE.findall(text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec.tolist()

        features: list[str] = list(tokens)
        for i in range(len(tokens) - 1):
            features.append(f"{tokens[i]}_{tokens[i + 1]}")
        for tok in tokens:
            if len(tok) >= 4:
                for j in range(len(tok) - 2):
                    features.append(f"c:{tok[j : j + 3]}")

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self._dimensions
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            vec[idx] += sign

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        else:
            vec[0] = 1.0
        return vec.tolist()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode_one(text)
