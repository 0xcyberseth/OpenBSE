"""Text embedders. ``HashingEmbedder`` is an offline stand-in for a sentence-transformer."""

from __future__ import annotations

from collections.abc import Sequence
from hashlib import blake2b
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Embedder(Protocol):
    """Maps texts to fixed-size vectors."""

    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return ``[len(texts), dim]`` float32."""
        ...


class HashingEmbedder:
    """Deterministic character n-gram hashing embedder (feature hashing, signed).

    Offline stand-in for a sentence-transformer: captures surface (character) similarity
    only, not semantics. Each character n-gram (n in ``ngram`` inclusive, on the
    lowercased text padded with one space each side) is hashed with blake2b (stable across
    processes, unlike ``hash()``) to a bucket and a sign; vectors are L2-normalised
    (all-zero for empty text).
    """

    def __init__(self, dim: int = 256, ngram: tuple[int, int] = (3, 5), seed: int = 0) -> None:
        if dim < 1:
            raise ValueError("dim must be >= 1")
        if not (1 <= ngram[0] <= ngram[1]):
            raise ValueError("ngram must satisfy 1 <= min <= max")
        self.dim = dim
        self.ngram = (int(ngram[0]), int(ngram[1]))
        self.seed = seed
        self._salt = int(seed).to_bytes(8, "little", signed=True)[:16]

    def _embed_one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        s = f" {text.lower()} " if text else ""
        for n in range(self.ngram[0], self.ngram[1] + 1):
            for i in range(len(s) - n + 1):
                d = blake2b(s[i : i + n].encode("utf-8"), digest_size=8, salt=self._salt).digest()
                h = int.from_bytes(d, "little")
                v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Embed ``texts`` to ``[n, dim]`` float32, rows L2-normalised (zeros if empty text)."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i] = self._embed_one(t)
        return out
