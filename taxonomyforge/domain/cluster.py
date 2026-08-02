"""k-means++ with automatic k selection by silhouette.

Everything here is seeded and vectorised. Seeded because the stable-id contract
is only meaningful if two runs over the same corpus produce the same clusters;
vectorised because the inner loop is a distance matrix and doing it in Python
costs two orders of magnitude.

The distance is **cosine**, applied to L2-normalised rows, which makes it
equivalent to squared Euclidean up to a constant - so Lloyd's algorithm still
converges monotonically while the geometry stays the one the embedder was built
for.

Choosing k
----------
There is no ground-truth k for "how many themes does this customer have". The
silhouette sweep over a bounded range is the honest answer: it measures whether
points sit closer to their own cluster than to the next-nearest one, needs no
labels, and its bounded range keeps the cost predictable. Complexity of the sweep
is O(|K| · iterations · n · k · d) for the fits and O(n²) for each silhouette,
which is why `silhouette_sample_cap` exists.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .embedding import l2_normalize
from .errors import ConvergenceFailedError, NotEnoughDataError, ValidationError

DEFAULT_SEED = 1_337
DEFAULT_MAX_ITERATIONS = 100
DEFAULT_TOLERANCE = 1e-6
SILHOUETTE_SAMPLE_CAP = 2_000


@dataclass(frozen=True, slots=True)
class ClusterResult:
    """A finished clustering plus everything needed to judge it."""

    labels: tuple[int, ...]
    centroids: np.ndarray
    inertia: float
    iterations: int
    silhouette: float
    converged: bool

    @property
    def k(self) -> int:
        return int(self.centroids.shape[0])

    def sizes(self) -> dict[int, int]:
        counts = {index: 0 for index in range(self.k)}
        for label in self.labels:
            counts[label] += 1
        return counts

    def members(self, cluster: int) -> tuple[int, ...]:
        return tuple(index for index, label in enumerate(self.labels) if label == cluster)

    def as_dict(self) -> dict[str, object]:
        return {
            "k": self.k,
            "inertia": round(self.inertia, 6),
            "iterations": self.iterations,
            "silhouette": round(self.silhouette, 6),
            "converged": self.converged,
            "sizes": self.sizes(),
        }


def _cosine_distances(matrix: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """`(n, k)` cosine distances in [0, 2]. Rows are pre-normalised by the caller."""
    return 1.0 - np.clip(matrix @ l2_normalize(centroids).T, -1.0, 1.0)


def kmeans_plus_plus_init(matrix: np.ndarray, k: int, seed: int = DEFAULT_SEED) -> np.ndarray:
    """D² seeding. Spreads the initial centroids instead of trusting luck."""
    rng = np.random.default_rng(seed)
    n = matrix.shape[0]
    if k > n:
        raise ValidationError("k must be <= the number of points", details={"k": k, "n": n})
    first = int(rng.integers(0, n))
    chosen = [first]
    closest = _cosine_distances(matrix, matrix[first : first + 1]).ravel() ** 2
    for _ in range(1, k):
        total = float(closest.sum())
        if total <= 0.0:
            # Every remaining point coincides with a chosen centre (all-identical
            # corpus). Fill deterministically rather than sampling from zeros.
            for candidate in range(n):
                if candidate not in chosen:
                    chosen.append(candidate)
                    break
            else:  # pragma: no cover - guarded by k <= n
                break
        else:
            probabilities = closest / total
            chosen.append(int(rng.choice(n, p=probabilities)))
        latest = _cosine_distances(matrix, matrix[chosen[-1] : chosen[-1] + 1]).ravel() ** 2
        closest = np.minimum(closest, latest)
    return matrix[chosen].copy()


def kmeans(
    matrix: np.ndarray,
    k: int,
    *,
    seed: int = DEFAULT_SEED,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    tolerance: float = DEFAULT_TOLERANCE,
    strict: bool = False,
) -> ClusterResult:
    """Lloyd's algorithm on cosine distance, seeded with k-means++.

    `strict=True` raises `ConvergenceFailedError` instead of returning a
    non-converged result - used by the saga, where silently shipping an
    unconverged taxonomy is worse than failing the run.
    """
    if matrix.ndim != 2:
        raise ValidationError("matrix must be 2-D")
    n = matrix.shape[0]
    if n == 0:
        raise NotEnoughDataError("cannot cluster an empty matrix")
    if k < 1:
        raise ValidationError("k must be >= 1", details={"k": k})
    if k > n:
        raise ValidationError("k must be <= the number of points", details={"k": k, "n": n})
    if max_iterations < 1:
        raise ValidationError("max_iterations must be >= 1")

    points = l2_normalize(np.asarray(matrix, dtype=np.float64))
    centroids = kmeans_plus_plus_init(points, k, seed)
    labels = np.zeros(n, dtype=np.int64)
    iterations = 0
    converged = False

    for iteration in range(1, max_iterations + 1):
        iterations = iteration
        distances = _cosine_distances(points, centroids)
        new_labels = np.argmin(distances, axis=1)
        updated = np.empty_like(centroids)
        for cluster in range(k):
            members = points[new_labels == cluster]
            if members.shape[0] == 0:
                # Re-seed an emptied cluster onto the worst-fitting point rather
                # than dropping it: silently returning k-1 clusters would break
                # every caller that indexes centroids by cluster id.
                worst = int(np.argmax(distances[np.arange(n), new_labels]))
                updated[cluster] = points[worst]
                new_labels[worst] = cluster
            else:
                updated[cluster] = members.mean(axis=0)
        updated = l2_normalize(updated)
        shift = float(np.abs(updated - centroids).max())
        centroids = updated
        labels = new_labels
        if shift <= tolerance:
            converged = True
            break

    if strict and not converged:
        raise ConvergenceFailedError(
            "k-means did not converge", details={"k": k, "iterations": iterations, "tolerance": tolerance}
        )

    distances = _cosine_distances(points, centroids)
    inertia = float((distances[np.arange(n), labels] ** 2).sum())
    score = silhouette(points, labels, cap=SILHOUETTE_SAMPLE_CAP, seed=seed)
    return ClusterResult(
        labels=tuple(int(label) for label in labels),
        centroids=centroids,
        inertia=inertia,
        iterations=iterations,
        silhouette=score,
        converged=converged,
    )


def silhouette(
    matrix: np.ndarray,
    labels: Sequence[int] | np.ndarray,
    *,
    cap: int = SILHOUETTE_SAMPLE_CAP,
    seed: int = DEFAULT_SEED,
) -> float:
    """Mean silhouette coefficient, sub-sampled above `cap` points.

    Returns 0.0 for degenerate inputs (one cluster, or every point its own
    cluster) because the coefficient is undefined there, and 0.0 is the neutral
    value the k-sweep should see.
    """
    array = np.asarray(labels, dtype=np.int64)
    n = array.shape[0]
    if n < 3:
        return 0.0
    unique = np.unique(array)
    if unique.shape[0] < 2 or unique.shape[0] >= n:
        return 0.0
    points = l2_normalize(np.asarray(matrix, dtype=np.float64))
    if n > cap:
        rng = np.random.default_rng(seed)
        index = np.sort(rng.choice(n, size=cap, replace=False))
        points, array = points[index], array[index]
        n = cap
        unique = np.unique(array)
        if unique.shape[0] < 2:
            return 0.0

    distances = 1.0 - np.clip(points @ points.T, -1.0, 1.0)
    np.fill_diagonal(distances, 0.0)
    scores = np.zeros(n, dtype=np.float64)
    masks = {int(cluster): (array == cluster) for cluster in unique}
    for position in range(n):
        own = int(array[position])
        own_mask = masks[own].copy()
        own_mask[position] = False
        own_size = int(own_mask.sum())
        if own_size == 0:
            scores[position] = 0.0
            continue
        cohesion = float(distances[position, own_mask].mean())
        separation = min(float(distances[position, masks[int(other)]].mean()) for other in unique if int(other) != own)
        denominator = max(cohesion, separation)
        scores[position] = 0.0 if denominator == 0.0 else (separation - cohesion) / denominator
    return float(scores.mean())


@dataclass(frozen=True, slots=True)
class KSelection:
    """The outcome of the k sweep, kept for the evolution report."""

    best_k: int
    best: ClusterResult
    scores: tuple[tuple[int, float], ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "best_k": self.best_k,
            "scores": [{"k": k, "silhouette": round(score, 6)} for k, score in self.scores],
            **self.best.as_dict(),
        }


def select_k(
    matrix: np.ndarray,
    *,
    k_min: int = 2,
    k_max: int = 12,
    seed: int = DEFAULT_SEED,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    tolerance: float = DEFAULT_TOLERANCE,
) -> KSelection:
    """Fit every k in `[k_min, k_max]` and keep the best silhouette.

    Ties break toward the *smaller* k. A smaller taxonomy that scores the same is
    strictly better for a human: fewer labels to review and fewer ids to keep
    stable across retrains.
    """
    n = int(np.asarray(matrix).shape[0])
    if n == 0:
        raise NotEnoughDataError("cannot select k on an empty matrix")
    if k_min < 1:
        raise ValidationError("k_min must be >= 1")
    if k_max < k_min:
        raise ValidationError("k_max must be >= k_min", details={"k_min": k_min, "k_max": k_max})

    upper = min(k_max, n)
    lower = min(k_min, upper)
    if n < 3:
        # Two records cannot be silhouetted; one cluster is the only honest answer.
        result = kmeans(matrix, 1, seed=seed, max_iterations=max_iterations, tolerance=tolerance)
        return KSelection(best_k=1, best=result, scores=((1, result.silhouette),))

    scores: list[tuple[int, float]] = []
    best = kmeans(matrix, lower, seed=seed, max_iterations=max_iterations, tolerance=tolerance)
    best_k = lower
    scores.append((lower, best.silhouette))
    for k in range(lower + 1, upper + 1):
        result = kmeans(matrix, k, seed=seed, max_iterations=max_iterations, tolerance=tolerance)
        scores.append((k, result.silhouette))
        if result.silhouette > best.silhouette + 1e-12:
            best, best_k = result, k
    return KSelection(best_k=best_k, best=best, scores=tuple(scores))
