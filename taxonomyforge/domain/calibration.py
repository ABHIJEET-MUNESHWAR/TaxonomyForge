"""Confidence calibration: making the number on the screen mean something.

A raw similarity of 0.8 is not "80% likely correct" - it is an arbitrary point on
an arbitrary scale. Analysts and downstream automation both treat it as a
probability anyway, so it has to be made into one. That is calibration.

Two fitters, both implemented here from first principles rather than pulled from
sklearn - the whole numeric core of this service is dependency-light and seeded
so results are reproducible, and both algorithms are short enough that a reader
can verify them:

    Platt scaling  logistic regression on a single feature, fitted by gradient
                   descent. Parametric, needs little data, assumes the
                   miscalibration is sigmoidal - usually true for margin-like
                   scores. O(iterations · n).

    Isotonic (PAVA) pool-adjacent-violators. Non-parametric, assumes only that
                   higher score means higher accuracy, so it fixes shapes Platt
                   cannot - but it overfits on small samples and cannot
                   extrapolate. O(n log n), dominated by the sort.

Measurement is by Expected Calibration Error (binned |confidence - accuracy|) and
Brier score (mean squared error of the probability). ECE is the one humans read;
Brier is the one that also punishes being confidently wrong.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from .errors import NotEnoughDataError, ValidationError

DEFAULT_BINS = 10
DEFAULT_ITERATIONS = 400
DEFAULT_LEARNING_RATE = 0.5
_EPSILON = 1e-12


def _validate_pairs(scores: Sequence[float], outcomes: Sequence[bool]) -> tuple[np.ndarray, np.ndarray]:
    if len(scores) != len(outcomes):
        raise ValidationError(
            "scores and outcomes must line up", details={"scores": len(scores), "outcomes": len(outcomes)}
        )
    values = np.asarray(scores, dtype=np.float64)
    labels = np.asarray([1.0 if outcome else 0.0 for outcome in outcomes], dtype=np.float64)
    if values.size and not np.isfinite(values).all():
        raise ValidationError("scores must be finite")
    return values, labels


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    """One row of a reliability diagram."""

    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float

    @property
    def gap(self) -> float:
        return abs(self.mean_confidence - self.accuracy)

    def as_dict(self) -> dict[str, object]:
        return {
            "lower": round(self.lower, 6),
            "upper": round(self.upper, 6),
            "count": self.count,
            "mean_confidence": round(self.mean_confidence, 6),
            "accuracy": round(self.accuracy, 6),
            "gap": round(self.gap, 6),
        }


def reliability_bins(
    scores: Sequence[float], outcomes: Sequence[bool], *, bins: int = DEFAULT_BINS
) -> tuple[ReliabilityBin, ...]:
    """Equal-width bins over [0, 1]. Empty bins are reported, not dropped.

    Keeping empty bins matters: a dashboard that hides them makes a model that
    only ever emits 0.9 look perfectly calibrated everywhere.
    """
    if bins < 1:
        raise ValidationError("bins must be >= 1")
    values, labels = _validate_pairs(scores, outcomes)
    edges = np.linspace(0.0, 1.0, bins + 1)
    clipped = np.clip(values, 0.0, 1.0)
    # `right=True` on the last edge so a confidence of exactly 1.0 lands in the
    # top bin instead of falling off the end.
    index = np.clip(np.digitize(clipped, edges[1:-1], right=False), 0, bins - 1) if values.size else np.zeros(0, int)
    result: list[ReliabilityBin] = []
    for position in range(bins):
        mask = index == position if values.size else np.zeros(0, dtype=bool)
        count = int(mask.sum())
        result.append(
            ReliabilityBin(
                lower=float(edges[position]),
                upper=float(edges[position + 1]),
                count=count,
                mean_confidence=float(clipped[mask].mean()) if count else 0.0,
                accuracy=float(labels[mask].mean()) if count else 0.0,
            )
        )
    return tuple(result)


def expected_calibration_error(scores: Sequence[float], outcomes: Sequence[bool], *, bins: int = DEFAULT_BINS) -> float:
    """Sample-weighted mean gap between confidence and accuracy. Lower is better."""
    populated = [bucket for bucket in reliability_bins(scores, outcomes, bins=bins) if bucket.count]
    total = sum(bucket.count for bucket in populated)
    if not total:
        return 0.0
    return float(sum(bucket.count * bucket.gap for bucket in populated) / total)


def brier_score(scores: Sequence[float], outcomes: Sequence[bool]) -> float:
    """Mean squared error of the probability. 0 is perfect, 0.25 is a coin flip."""
    values, labels = _validate_pairs(scores, outcomes)
    if values.size == 0:
        return 0.0
    return float(np.mean((np.clip(values, 0.0, 1.0) - labels) ** 2))


@runtime_checkable
class Calibrator(Protocol):
    """Anything that maps a raw score to a probability."""

    def transform(self, score: float) -> float: ...

    def transform_many(self, scores: Sequence[float]) -> tuple[float, ...]: ...

    def describe(self) -> dict[str, object]: ...


@dataclass(frozen=True, slots=True)
class IdentityCalibrator:
    """The honest default before any golden labels exist."""

    def transform(self, score: float) -> float:
        return float(max(0.0, min(1.0, score)))

    def transform_many(self, scores: Sequence[float]) -> tuple[float, ...]:
        return tuple(self.transform(score) for score in scores)

    def describe(self) -> dict[str, object]:
        return {"kind": "identity"}


@dataclass(frozen=True, slots=True)
class PlattCalibrator:
    """`sigmoid(a·x + b)`, fitted by full-batch gradient descent."""

    a: float
    b: float
    iterations: int = 0
    log_loss: float = 0.0

    def transform(self, score: float) -> float:
        return _sigmoid(self.a * float(score) + self.b)

    def transform_many(self, scores: Sequence[float]) -> tuple[float, ...]:
        return tuple(self.transform(score) for score in scores)

    def describe(self) -> dict[str, object]:
        return {
            "kind": "platt",
            "a": round(self.a, 6),
            "b": round(self.b, 6),
            "iterations": self.iterations,
            "log_loss": round(self.log_loss, 6),
        }


def _sigmoid(value: float) -> float:
    # Branch on the sign to keep exp() away from overflow on large |value|.
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    scaled = math.exp(value)
    return scaled / (1.0 + scaled)


def fit_platt(
    scores: Sequence[float],
    outcomes: Sequence[bool],
    *,
    iterations: int = DEFAULT_ITERATIONS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> PlattCalibrator:
    """Fit a one-feature logistic model.

    Targets are smoothed toward the class priors (Platt's own recommendation):
    with a small golden set, hard 0/1 targets drive `a` toward infinity and
    produce a calibrator that only ever emits 0 or 1 - the opposite of the goal.
    """
    values, labels = _validate_pairs(scores, outcomes)
    if values.size < 2:
        raise NotEnoughDataError("Platt scaling needs at least 2 observations", details={"n": int(values.size)})
    if iterations < 1:
        raise ValidationError("iterations must be >= 1")
    if learning_rate <= 0.0:
        raise ValidationError("learning_rate must be > 0")

    positives = float(labels.sum())
    negatives = float(labels.size - positives)
    high = (positives + 1.0) / (positives + 2.0)
    low = 1.0 / (negatives + 2.0)
    targets = np.where(labels > 0.5, high, low)

    a, b = 1.0, 0.0
    n = float(values.size)
    loss = 0.0
    for _ in range(iterations):
        logits = a * values + b
        predictions = 1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))
        error = predictions - targets
        a -= learning_rate * float((error * values).sum()) / n
        b -= learning_rate * float(error.sum()) / n
        clipped = np.clip(predictions, _EPSILON, 1.0 - _EPSILON)
        loss = float(-np.mean(targets * np.log(clipped) + (1.0 - targets) * np.log(1.0 - clipped)))
    return PlattCalibrator(a=a, b=b, iterations=iterations, log_loss=loss)


@dataclass(frozen=True, slots=True)
class IsotonicCalibrator:
    """A monotone step function learned by pool-adjacent-violators."""

    thresholds: tuple[float, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.thresholds) != len(self.values):
            raise ValidationError("thresholds and values must line up")
        if not self.thresholds:
            raise ValidationError("an isotonic calibrator needs at least one knot")

    def transform(self, score: float) -> float:
        # Clamp outside the fitted range: isotonic regression cannot extrapolate,
        # and pretending otherwise is how you get a confident answer off-domain.
        position = int(np.searchsorted(np.asarray(self.thresholds), float(score), side="right")) - 1
        if position < 0:
            return float(self.values[0])
        return float(self.values[min(position, len(self.values) - 1)])

    def transform_many(self, scores: Sequence[float]) -> tuple[float, ...]:
        return tuple(self.transform(score) for score in scores)

    def describe(self) -> dict[str, object]:
        return {"kind": "isotonic", "knots": len(self.thresholds)}


def fit_isotonic(scores: Sequence[float], outcomes: Sequence[bool]) -> IsotonicCalibrator:
    """PAVA: sort by score, then pool any adjacent pair that violates monotonicity."""
    values, labels = _validate_pairs(scores, outcomes)
    if values.size < 2:
        raise NotEnoughDataError("isotonic regression needs at least 2 observations")
    order = np.argsort(values, kind="stable")
    sorted_scores = values[order]
    blocks: list[list[float]] = []  # [sum, weight, start_score]
    for score, label in zip(sorted_scores, labels[order], strict=True):
        blocks.append([float(label), 1.0, float(score)])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            last = blocks.pop()
            blocks[-1][0] += last[0]
            blocks[-1][1] += last[1]
    return IsotonicCalibrator(
        thresholds=tuple(block[2] for block in blocks),
        values=tuple(min(1.0, max(0.0, block[0] / block[1])) for block in blocks),
    )


@dataclass(frozen=True, slots=True)
class CalibrationReport:
    """Before/after, so a bad calibrator can be rejected instead of shipped."""

    method: str
    samples: int
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    bins: tuple[ReliabilityBin, ...]

    @property
    def improved(self) -> bool:
        return self.ece_after <= self.ece_before + 1e-9

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "samples": self.samples,
            "ece_before": round(self.ece_before, 6),
            "ece_after": round(self.ece_after, 6),
            "brier_before": round(self.brier_before, 6),
            "brier_after": round(self.brier_after, 6),
            "improved": self.improved,
            "bins": [bucket.as_dict() for bucket in self.bins],
        }


def calibrate(
    scores: Sequence[float],
    outcomes: Sequence[bool],
    *,
    method: str = "platt",
    bins: int = DEFAULT_BINS,
) -> tuple[Calibrator, CalibrationReport]:
    """Fit, measure, and refuse to make things worse.

    If the fitted calibrator has a worse ECE than the raw scores, the identity
    calibrator is returned instead. A calibration step that can only help is one
    fewer thing that can silently degrade a promotion.
    """
    values, _labels = _validate_pairs(scores, outcomes)
    ece_before = expected_calibration_error(scores, outcomes, bins=bins)
    brier_before = brier_score(scores, outcomes)

    if values.size < 2:
        raise NotEnoughDataError("calibration needs at least 2 observations", details={"n": int(values.size)})
    if method == "platt":
        fitted: Calibrator = fit_platt(scores, outcomes)
    elif method == "isotonic":
        fitted = fit_isotonic(scores, outcomes)
    elif method == "identity":
        fitted = IdentityCalibrator()
    else:
        raise ValidationError("unknown calibration method", details={"method": method})

    adjusted = fitted.transform_many(scores)
    ece_after = expected_calibration_error(adjusted, outcomes, bins=bins)
    if ece_after > ece_before + 1e-9:
        fitted = IdentityCalibrator()
        adjusted = fitted.transform_many(scores)
        ece_after = expected_calibration_error(adjusted, outcomes, bins=bins)
        method = "identity"

    report = CalibrationReport(
        method=method,
        samples=int(values.size),
        ece_before=ece_before,
        ece_after=ece_after,
        brier_before=brier_before,
        brier_after=brier_score(adjusted, outcomes),
        bins=reliability_bins(adjusted, outcomes, bins=bins),
    )
    return fitted, report
