"""A deterministic, dependency-free text embedder.

Why not a transformer? Three reasons, in order of importance:

1. **Reproducibility.** The stable-id guarantee is only testable if the same
   corpus embeds to the same vectors on every machine and every run. A hosted
   model behind an API makes every golden test flaky and every regression
   un-bisectable.
2. **No cold start.** A brand-new tenant gets a taxonomy in milliseconds with no
   model download, no GPU and no network.
3. **It is the fallback anyway.** Anything that calls out has to degrade to
   something local, so the local path has to be good enough to ship.

The construction is the hashing trick over two feature families:

    token unigrams + bigrams   captures word order in short phrases
    character 3..5-grams       captures typos, morphology and non-English text

Each feature is hashed to a (index, sign) pair with a seeded BLAKE2b, weighted by
sublinear term frequency, summed, and L2-normalised. Signed hashing keeps
collisions unbiased in expectation, which is what makes a 256-dimension sketch
behave far better than its size suggests.

Complexity: O(len(text)) per document, O(dim) memory. `encode_batch` is O(n·L).
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .errors import ValidationError
from .model import Vector, normalize_text

DEFAULT_DIM = 256
DEFAULT_SEED = 1_337
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_'\-]*")

MIN_CHAR_NGRAM = 3
MAX_CHAR_NGRAM = 5


def _hash(feature: str, seed: int) -> tuple[int, float]:
    """Map a feature to a bucket and a sign. Deterministic across processes."""
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8, key=seed.to_bytes(4, "big")).digest()
    raw = int.from_bytes(digest, "big")
    return raw >> 1, 1.0 if raw & 1 else -1.0


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def features(text: str, *, char_ngrams: bool = True) -> Counter[str]:
    """The bag of features one document contributes."""
    cleaned = normalize_text(text).lower()
    bag: Counter[str] = Counter()
    tokens = _tokens(cleaned)
    for token in tokens:
        bag[f"w:{token}"] += 1
    for left, right in zip(tokens, tokens[1:], strict=False):
        bag[f"b:{left}_{right}"] += 1
    if char_ngrams:
        # Pad so word boundaries become features in their own right; without the
        # padding "port" inside "export" and "port" alone look identical.
        padded = f" {cleaned} "
        for width in range(MIN_CHAR_NGRAM, MAX_CHAR_NGRAM + 1):
            for start in range(len(padded) - width + 1):
                bag[f"c:{padded[start : start + width]}"] += 1
    return bag


@dataclass(frozen=True, slots=True)
class HashingEmbedder:
    """Seeded hashing embedder. Frozen, so one instance is safe to share."""

    dim: int = DEFAULT_DIM
    seed: int = DEFAULT_SEED
    char_ngrams: bool = True
    name: str = "hashing-v1"

    def __post_init__(self) -> None:
        if self.dim < 8:
            raise ValidationError("dim must be >= 8", details={"dim": self.dim})
        if self.dim > 8192:
            raise ValidationError("dim must be <= 8192", details={"dim": self.dim})
        if self.seed < 0:
            raise ValidationError("seed must be >= 0")

    def encode(self, text: str) -> Vector:
        """One document to one L2-normalised vector."""
        return Vector.of(self._encode_array(text))

    def _encode_array(self, text: str) -> np.ndarray:
        accumulator = np.zeros(self.dim, dtype=np.float64)
        for feature, count in features(text, char_ngrams=self.char_ngrams).items():
            index, sign = _hash(feature, self.seed)
            # Sublinear tf: a word repeated ten times is not ten times the signal.
            accumulator[index % self.dim] += sign * (1.0 + math.log(count))
        magnitude = float(np.linalg.norm(accumulator))
        if magnitude > 0.0:
            accumulator /= magnitude
        return accumulator

    def encode_batch(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        return tuple(self.encode(text) for text in texts)

    def encode_matrix(self, texts: Sequence[str]) -> np.ndarray:
        """`(n, dim)` float64 matrix - the form every numeric kernel wants."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float64)
        matrix = np.zeros((len(texts), self.dim), dtype=np.float64)
        for row, text in enumerate(texts):
            matrix[row] = self._encode_array(text)
        return matrix

    def describe(self) -> dict[str, object]:
        return {"name": self.name, "dim": self.dim, "seed": self.seed, "char_ngrams": self.char_ngrams}


def to_matrix(vectors: Sequence[Vector]) -> np.ndarray:
    """Stack vectors into `(n, dim)`, rejecting a ragged batch loudly."""
    if not vectors:
        return np.zeros((0, 0), dtype=np.float64)
    dim = vectors[0].dim
    if any(vector.dim != dim for vector in vectors):
        raise ValidationError("all vectors must share a dimension")
    return np.asarray([vector.values for vector in vectors], dtype=np.float64)


def from_matrix(matrix: np.ndarray) -> tuple[Vector, ...]:
    return tuple(Vector.of(row.tolist()) for row in np.atleast_2d(matrix))


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Row-wise normalisation that leaves all-zero rows alone rather than NaN."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, 1.0, norms)
    return matrix / safe


def cosine_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """`(n, m)` pairwise cosine similarity. One BLAS call after normalisation."""
    if left.size == 0 or right.size == 0:
        return np.zeros((left.shape[0], right.shape[0]), dtype=np.float64)
    if left.shape[1] != right.shape[1]:
        raise ValidationError(
            "cosine needs matching dimensions", details={"left": left.shape[1], "right": right.shape[1]}
        )
    return np.clip(l2_normalize(left) @ l2_normalize(right).T, -1.0, 1.0)


def centroid(matrix: np.ndarray) -> np.ndarray:
    """Mean row, re-normalised. On an empty block returns a zero vector."""
    if matrix.size == 0:
        return np.zeros(matrix.shape[1] if matrix.ndim == 2 else 0, dtype=np.float64)
    mean = matrix.mean(axis=0)
    magnitude = float(np.linalg.norm(mean))
    return mean / magnitude if magnitude > 0.0 else mean
