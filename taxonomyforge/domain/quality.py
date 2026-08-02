"""Quality measurement and the gate that stands between a retrain and production.

Everything upstream of here is a proposal. This module decides whether the
proposal is allowed to become the taxonomy that customers see.

Two families of evidence:

*Label quality* - per-node precision/recall/F1 against a golden set, aggregated
both macro (every theme counts once) and micro (every record counts once). Both
are reported because they disagree in exactly the situation that matters: a long
tail of small, badly-modelled themes tanks macro-F1 while micro-F1 stays high on
the back of two big buckets. Optimising only micro is how a taxonomy becomes
useless for the themes people actually escalate about.

*Structural and behavioural health* - coverage, abstain rate, id retention,
label churn, calibration error, and an optional LLM judge score.

`QualityGate` then turns thresholds into a pass/fail with **itemised reasons**.
Itemised, because "quality gate failed" is not an actionable message; "macro F1
0.41 < 0.55; id retention 0.62 < 0.80" tells an analyst what to look at.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from .errors import ValidationError


class GateOutcome(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass(frozen=True, slots=True)
class NodeScore:
    """Precision/recall/F1 for one node."""

    node_id: str
    label: str
    true_positives: int
    false_positives: int
    false_negatives: int

    @property
    def support(self) -> int:
        return self.true_positives + self.false_negatives

    @property
    def precision(self) -> float:
        predicted = self.true_positives + self.false_positives
        return self.true_positives / predicted if predicted else 0.0

    @property
    def recall(self) -> float:
        return self.true_positives / self.support if self.support else 0.0

    @property
    def f1(self) -> float:
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "node_id": self.node_id,
            "label": self.label,
            "support": self.support,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1": round(self.f1, 6),
        }


@dataclass(frozen=True, slots=True)
class QualityReport:
    """Everything the gate reads, in one serialisable object."""

    per_node: tuple[NodeScore, ...]
    macro_f1: float
    micro_f1: float
    macro_precision: float
    macro_recall: float
    coverage: float
    abstain_rate: float
    evaluated: int
    judge_score: float = 0.0
    judge_samples: int = 0
    calibration_error: float = 0.0

    def worst(self, limit: int = 3) -> tuple[NodeScore, ...]:
        """The nodes to fix first: lowest F1, then largest support."""
        return tuple(sorted(self.per_node, key=lambda score: (score.f1, -score.support))[:limit])

    def as_dict(self) -> dict[str, object]:
        return {
            "macro_f1": round(self.macro_f1, 6),
            "micro_f1": round(self.micro_f1, 6),
            "macro_precision": round(self.macro_precision, 6),
            "macro_recall": round(self.macro_recall, 6),
            "coverage": round(self.coverage, 6),
            "abstain_rate": round(self.abstain_rate, 6),
            "evaluated": self.evaluated,
            "judge_score": round(self.judge_score, 6),
            "judge_samples": self.judge_samples,
            "calibration_error": round(self.calibration_error, 6),
            "per_node": [score.as_dict() for score in self.per_node],
            "worst": [score.as_dict() for score in self.worst()],
        }


def score_nodes(
    predicted: Mapping[str, str],
    golden: Mapping[str, str],
    *,
    labels: Mapping[str, str] | None = None,
) -> tuple[NodeScore, ...]:
    """Confusion counts per node over the records present in both maps.

    A record in the golden set that the classifier abstained on counts as a false
    negative, never as a free pass. Abstention is a legitimate behaviour, but it
    is not correctness, and letting it vanish from recall would make the abstain
    threshold a knob for inflating the score.
    """
    names = dict(labels or {})
    node_ids = sorted(set(predicted.values()) | set(golden.values()))
    counts = {node_id: [0, 0, 0] for node_id in node_ids}

    # Only records with a golden label carry evidence; predictions on unlabelled
    # records are neither right nor wrong and must not move the score.
    for record_id, actual in golden.items():
        guess = predicted.get(record_id)
        if guess == actual:
            counts[actual][0] += 1
        else:
            counts[actual][2] += 1
            if guess is not None:
                counts[guess][1] += 1
    return tuple(
        NodeScore(
            node_id=node_id,
            label=names.get(node_id, node_id),
            true_positives=counts[node_id][0],
            false_positives=counts[node_id][1],
            false_negatives=counts[node_id][2],
        )
        for node_id in node_ids
    )


def build_report(
    predicted: Mapping[str, str],
    golden: Mapping[str, str],
    *,
    labels: Mapping[str, str] | None = None,
    total_records: int | None = None,
    abstained: int = 0,
    judge_scores: Sequence[float] = (),
    calibration_error: float = 0.0,
) -> QualityReport:
    """Aggregate per-node scores plus behavioural metrics into one report."""
    if abstained < 0:
        raise ValidationError("abstained must be >= 0")
    per_node = score_nodes(predicted, golden, labels=labels)
    scored = tuple(score for score in per_node if score.support or score.false_positives)

    macro_f1 = sum(score.f1 for score in scored) / len(scored) if scored else 0.0
    macro_precision = sum(score.precision for score in scored) / len(scored) if scored else 0.0
    macro_recall = sum(score.recall for score in scored) / len(scored) if scored else 0.0

    true_positives = sum(score.true_positives for score in per_node)
    false_positives = sum(score.false_positives for score in per_node)
    false_negatives = sum(score.false_negatives for score in per_node)
    micro_precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    micro_recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    micro_total = micro_precision + micro_recall
    micro_f1 = 2 * micro_precision * micro_recall / micro_total if micro_total else 0.0

    total = total_records if total_records is not None else len(predicted) + abstained
    abstain = abstained / total if total else 0.0
    return QualityReport(
        per_node=per_node,
        macro_f1=macro_f1,
        micro_f1=micro_f1,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        coverage=1.0 - abstain,
        abstain_rate=abstain,
        evaluated=len(set(predicted) & set(golden)),
        judge_score=sum(judge_scores) / len(judge_scores) if judge_scores else 0.0,
        judge_samples=len(judge_scores),
        calibration_error=calibration_error,
    )


@dataclass(frozen=True, slots=True)
class GateResult:
    """Pass/fail plus the itemised reasons, both directions."""

    outcome: GateOutcome
    reasons: tuple[str, ...]
    warnings: tuple[str, ...] = ()

    @property
    def passed(self) -> bool:
        return self.outcome is not GateOutcome.FAIL

    def as_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome.value,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class QualityGate:
    """Configured thresholds. A value object, so a tenant can carry its own."""

    min_macro_f1: float = 0.45
    min_micro_f1: float = 0.45
    min_coverage: float = 0.60
    max_abstain_rate: float = 0.40
    min_id_retention: float = 0.70
    max_label_churn: float = 0.50
    max_calibration_error: float = 0.20
    min_judge_score: float = 0.0
    min_evaluated: int = 0

    def __post_init__(self) -> None:
        for name in ("min_macro_f1", "min_micro_f1", "min_coverage", "max_abstain_rate"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValidationError(f"{name} must be in [0, 1]", details={name: value})
        if self.min_evaluated < 0:
            raise ValidationError("min_evaluated must be >= 0")

    def evaluate(
        self,
        report: QualityReport,
        *,
        id_retention: float = 1.0,
        label_churn: float = 0.0,
    ) -> GateResult:
        """Check every threshold and report *all* failures, not just the first.

        Failing fast on the first breach would make an analyst re-run the whole
        induction once per problem. One run, one complete list.
        """
        reasons: list[str] = []
        warnings: list[str] = []

        def check(condition: bool, message: str) -> None:
            if not condition:
                reasons.append(message)

        if report.evaluated < self.min_evaluated:
            reasons.append(f"evaluated {report.evaluated} < required {self.min_evaluated}")
        elif report.evaluated == 0:
            # No golden labels: label quality is unknowable, so skip those checks
            # rather than failing a tenant who has not labelled anything yet.
            warnings.append("no golden labels: label-quality checks were skipped")
        else:
            check(report.macro_f1 >= self.min_macro_f1, f"macro F1 {report.macro_f1:.4f} < {self.min_macro_f1:.4f}")
            check(report.micro_f1 >= self.min_micro_f1, f"micro F1 {report.micro_f1:.4f} < {self.min_micro_f1:.4f}")

        check(report.coverage >= self.min_coverage, f"coverage {report.coverage:.4f} < {self.min_coverage:.4f}")
        check(
            report.abstain_rate <= self.max_abstain_rate,
            f"abstain rate {report.abstain_rate:.4f} > {self.max_abstain_rate:.4f}",
        )
        check(id_retention >= self.min_id_retention, f"id retention {id_retention:.4f} < {self.min_id_retention:.4f}")
        check(label_churn <= self.max_label_churn, f"label churn {label_churn:.4f} > {self.max_label_churn:.4f}")
        check(
            report.calibration_error <= self.max_calibration_error,
            f"calibration error {report.calibration_error:.4f} > {self.max_calibration_error:.4f}",
        )
        if report.judge_samples:
            check(
                report.judge_score >= self.min_judge_score,
                f"judge score {report.judge_score:.4f} < {self.min_judge_score:.4f}",
            )
        elif self.min_judge_score > 0.0:
            warnings.append("judge threshold configured but no judge samples were supplied")

        if reasons:
            return GateResult(outcome=GateOutcome.FAIL, reasons=tuple(reasons), warnings=tuple(warnings))
        outcome = GateOutcome.WARN if warnings else GateOutcome.PASS
        return GateResult(outcome=outcome, reasons=(), warnings=tuple(warnings))

    def as_dict(self) -> dict[str, object]:
        return {
            "min_macro_f1": self.min_macro_f1,
            "min_micro_f1": self.min_micro_f1,
            "min_coverage": self.min_coverage,
            "max_abstain_rate": self.max_abstain_rate,
            "min_id_retention": self.min_id_retention,
            "max_label_churn": self.max_label_churn,
            "max_calibration_error": self.max_calibration_error,
            "min_judge_score": self.min_judge_score,
            "min_evaluated": self.min_evaluated,
        }
