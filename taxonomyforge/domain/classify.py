"""Assigning records to taxonomy nodes - with the option to say "I don't know".

Nearest centroid is the classifier. It has no training step, so a freshly induced
taxonomy is usable the instant it exists, and its decision is one number an
analyst can inspect ("this record is 0.71 similar to *Billing double charge*").

The interesting part is **abstention**. A classifier that must answer will file
genuinely novel feedback under whatever theme is least wrong, which is how a
taxonomy quietly stops reflecting reality: the emerging issue is invisible
because it was absorbed into an old bucket. Two independent gates prevent that:

    score  - top-1 similarity must clear an absolute floor
    margin - top-1 must beat top-2 by enough that the choice is not a coin flip

Failing either produces an abstention, and abstentions are the input signal for
"induce a new node next time". Abstain rate is therefore a first-class metric,
not an error rate: driving it to zero would be a regression.

Complexity: one `(n, k)` matrix product, O(n·k·d), fully vectorised.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .embedding import cosine_matrix
from .errors import ValidationError
from .model import Assignment, NodeId, RecordId, TaxonomyNode, Vector

DEFAULT_SCORE_THRESHOLD = 0.35
DEFAULT_MARGIN_THRESHOLD = 0.05


@dataclass(frozen=True, slots=True)
class ClassifierConfig:
    """The two gates, plus whether abstention is permitted at all."""

    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD
    allow_abstain: bool = True

    def __post_init__(self) -> None:
        if not -1.0 <= self.score_threshold <= 1.0:
            raise ValidationError("score_threshold must be in [-1, 1]")
        if not 0.0 <= self.margin_threshold <= 2.0:
            raise ValidationError("margin_threshold must be in [0, 2]")


@dataclass(frozen=True, slots=True)
class Candidate:
    """One scored option for one record, kept for explainability."""

    node_id: NodeId
    label: str
    score: float

    def as_dict(self) -> dict[str, object]:
        return {"node_id": self.node_id.value, "label": self.label, "score": round(self.score, 6)}


@dataclass(frozen=True, slots=True)
class Decision:
    """The full outcome of classifying one record."""

    record_id: RecordId
    assignment: Assignment
    candidates: tuple[Candidate, ...]
    margin: float

    @property
    def abstained(self) -> bool:
        return self.assignment.abstained

    def as_dict(self) -> dict[str, object]:
        return {
            "record_id": self.record_id.value,
            "node_id": self.assignment.node_id.value if self.assignment.node_id else None,
            "score": round(self.assignment.raw_score, 6),
            "confidence": round(self.assignment.confidence, 6),
            "margin": round(self.margin, 6),
            "abstained": self.abstained,
            "candidates": [candidate.as_dict() for candidate in self.candidates],
        }


def confidence_from(score: float, margin: float) -> float:
    """Squash (similarity, margin) into a [0, 1] score.

    This is deliberately *uncalibrated* - it is a monotone heuristic. Turning it
    into a probability is `calibration`'s job, and keeping the two separate is
    what lets the calibrator be fitted, evaluated and swapped without touching
    the classifier.
    """
    base = (max(-1.0, min(1.0, score)) + 1.0) / 2.0
    return float(max(0.0, min(1.0, base * (0.75 + 0.25 * min(1.0, margin / 0.25)))))


def classify_matrix(
    vectors: np.ndarray,
    nodes: Sequence[TaxonomyNode],
    *,
    config: ClassifierConfig | None = None,
    top_k: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score every record against every node.

    Returns `(order, scores, margins)` where `order` is `(n, top_k)` node indices
    best-first. Separated from `classify_records` so benchmarks can measure the
    numeric kernel without paying for domain object construction.
    """
    settings = config or ClassifierConfig()
    del settings  # thresholds are applied by the caller; kept for symmetry
    if not nodes:
        raise ValidationError("cannot classify against an empty taxonomy")
    matrix = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    if matrix.size == 0:
        empty = np.zeros((0, 0), dtype=np.float64)
        return empty.astype(np.int64), empty, np.zeros(0, dtype=np.float64)
    centroids = np.asarray([node.centroid.values for node in nodes], dtype=np.float64)
    similarity = cosine_matrix(matrix, centroids)
    width = min(top_k, similarity.shape[1])
    order = np.argsort(-similarity, axis=1, kind="stable")[:, :width]
    scores = np.take_along_axis(similarity, order, axis=1)
    margins = scores[:, 0] - scores[:, 1] if width > 1 else scores[:, 0].copy()
    return order, scores, margins


def classify_records(
    record_ids: Sequence[RecordId],
    vectors: Sequence[Vector],
    nodes: Sequence[TaxonomyNode],
    *,
    config: ClassifierConfig | None = None,
    top_k: int = 3,
) -> tuple[Decision, ...]:
    """Batch-classify records into a taxonomy."""
    if len(record_ids) != len(vectors):
        raise ValidationError(
            "record ids and vectors must line up",
            details={"records": len(record_ids), "vectors": len(vectors)},
        )
    if not record_ids:
        return ()
    settings = config or ClassifierConfig()
    matrix = np.asarray([vector.values for vector in vectors], dtype=np.float64)
    order, scores, margins = classify_matrix(matrix, nodes, config=settings, top_k=top_k)

    decisions: list[Decision] = []
    for row, record_id in enumerate(record_ids):
        candidates = tuple(
            Candidate(node_id=nodes[int(index)].id, label=nodes[int(index)].label, score=float(scores[row, column]))
            for column, index in enumerate(order[row])
        )
        best = candidates[0]
        margin = float(margins[row])
        abstain = settings.allow_abstain and (
            best.score < settings.score_threshold or margin < settings.margin_threshold
        )
        decisions.append(
            Decision(
                record_id=record_id,
                assignment=Assignment(
                    record_id=record_id,
                    # An abstention names no node: the invariant exists so that
                    # no downstream consumer can accidentally treat a refusal as
                    # an answer. The runner-up is still visible in `candidates`.
                    node_id=None if abstain else best.node_id,
                    raw_score=best.score,
                    confidence=confidence_from(best.score, margin),
                    abstained=abstain,
                ),
                candidates=candidates,
                margin=margin,
            )
        )
    return tuple(decisions)


def abstain_rate(decisions: Sequence[Decision]) -> float:
    if not decisions:
        return 0.0
    return sum(1 for decision in decisions if decision.abstained) / len(decisions)


def coverage(decisions: Sequence[Decision]) -> float:
    """Share of records that got a confident answer."""
    return 1.0 - abstain_rate(decisions)


def assignment_map(decisions: Sequence[Decision], *, include_abstained: bool = False) -> dict[str, str]:
    """`record id -> node id`, the form the ARI computation consumes.

    With `include_abstained`, a refusal maps to the top candidate it *would*
    have chosen - useful for measuring grouping stability, never for reporting.
    """
    mapping: dict[str, str] = {}
    for decision in decisions:
        if decision.assignment.node_id is not None:
            mapping[decision.record_id.value] = decision.assignment.node_id.value
        elif include_abstained and decision.candidates:
            mapping[decision.record_id.value] = decision.candidates[0].node_id.value
    return mapping


def node_histogram(decisions: Sequence[Decision]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for decision in decisions:
        if decision.abstained:
            continue
        key = decision.assignment.node_id.value
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
