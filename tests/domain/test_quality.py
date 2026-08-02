"""Quality scoring and the promotion gate."""

from __future__ import annotations

import pytest

from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.quality import (
    GateOutcome,
    NodeScore,
    QualityGate,
    build_report,
    score_nodes,
)

GOLDEN = {"r1": "export", "r2": "export", "r3": "billing", "r4": "billing"}
PERFECT = dict(GOLDEN)


def report(predicted, golden=None, **kwargs):
    return build_report(predicted, golden if golden is not None else GOLDEN, **kwargs)


class TestNodeScore:
    def test_precision_recall_and_f1_on_a_clean_split(self) -> None:
        score = NodeScore(node_id="n1", label="A", true_positives=6, false_positives=2, false_negatives=2)
        assert score.precision == pytest.approx(0.75)
        assert score.recall == pytest.approx(0.75)
        assert score.f1 == pytest.approx(0.75)

    def test_a_node_with_no_evidence_scores_zero_rather_than_dividing_by_zero(self) -> None:
        score = NodeScore(node_id="n1", label="A", true_positives=0, false_positives=0, false_negatives=0)
        assert score.precision == 0.0
        assert score.recall == 0.0
        assert score.f1 == 0.0

    def test_perfect_precision_with_zero_recall_gives_zero_f1(self) -> None:
        score = NodeScore(node_id="n1", label="A", true_positives=0, false_positives=0, false_negatives=5)
        assert score.f1 == 0.0

    def test_support_counts_the_golden_records(self) -> None:
        assert NodeScore(node_id="n1", label="A", true_positives=3, false_positives=9, false_negatives=2).support == 5


class TestScoreNodes:
    def test_a_perfect_classifier_has_no_errors(self) -> None:
        scores = {score.node_id: score for score in score_nodes(PERFECT, GOLDEN)}
        assert all(score.false_positives == 0 and score.false_negatives == 0 for score in scores.values())

    def test_a_wrong_prediction_is_both_a_false_positive_and_a_false_negative(self) -> None:
        scores = {score.node_id: score for score in score_nodes({**PERFECT, "r1": "billing"}, GOLDEN)}
        assert scores["billing"].false_positives == 1
        assert scores["export"].false_negatives == 1

    def test_an_abstention_counts_as_a_miss_not_a_free_pass(self) -> None:
        # If abstaining were free, raising the abstain threshold would be a knob
        # for making the quality report look better without improving anything.
        predicted = {key: value for key, value in PERFECT.items() if key != "r1"}
        scores = {score.node_id: score for score in score_nodes(predicted, GOLDEN)}
        assert scores["export"].false_negatives == 1
        assert scores["export"].false_positives == 0

    def test_predictions_on_unlabelled_records_do_not_move_the_score(self) -> None:
        with_extra = score_nodes({**PERFECT, "r99": "export"}, GOLDEN)
        without = score_nodes(PERFECT, GOLDEN)
        assert [score.as_dict() for score in with_extra] == [score.as_dict() for score in without]

    def test_human_labels_are_carried_through(self) -> None:
        scores = score_nodes(PERFECT, GOLDEN, labels={"export": "Export fails"})
        assert any(score.label == "Export fails" for score in scores)

    def test_an_empty_golden_set_scores_nothing(self) -> None:
        assert score_nodes({}, {}) == ()


class TestBuildReport:
    def test_a_perfect_classifier_scores_one(self) -> None:
        result = report(PERFECT)
        assert result.macro_f1 == pytest.approx(1.0)
        assert result.micro_f1 == pytest.approx(1.0)

    def test_coverage_and_abstain_rate_are_complements(self) -> None:
        result = report(PERFECT, total_records=8, abstained=4)
        assert result.coverage == pytest.approx(0.5)
        assert result.abstain_rate == pytest.approx(0.5)

    def test_evaluated_counts_only_the_overlap(self) -> None:
        assert report({**PERFECT, "r99": "export"}).evaluated == 4

    def test_judge_scores_are_averaged(self) -> None:
        result = report(PERFECT, judge_scores=[0.8, 0.6])
        assert result.judge_score == pytest.approx(0.7)
        assert result.judge_samples == 2

    def test_no_records_at_all_does_not_divide_by_zero(self) -> None:
        result = build_report({}, {})
        assert result.macro_f1 == 0.0
        assert result.coverage == 1.0

    def test_a_negative_abstention_count_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            build_report(PERFECT, GOLDEN, abstained=-1)

    def test_the_worst_nodes_come_first(self) -> None:
        result = report({**PERFECT, "r1": "billing", "r2": "billing"})
        assert result.worst(1)[0].node_id == "export"

    def test_the_report_serialises(self) -> None:
        payload = report(PERFECT).as_dict()
        assert payload["macro_f1"] == pytest.approx(1.0)
        assert payload["per_node"]


class TestQualityGate:
    def test_a_good_report_passes(self) -> None:
        result = QualityGate().evaluate(report(PERFECT), id_retention=1.0, label_churn=0.0)
        assert result.outcome is GateOutcome.PASS
        assert result.passed

    def test_poor_f1_fails(self) -> None:
        result = QualityGate().evaluate(report({"r1": "billing", "r2": "billing", "r3": "export", "r4": "export"}))
        assert result.outcome is GateOutcome.FAIL
        assert not result.passed
        assert any("macro F1" in reason for reason in result.reasons)

    def test_every_breach_is_reported_not_just_the_first(self) -> None:
        # One induction run should tell an analyst everything that is wrong, not
        # force a re-run per problem.
        bad = report({"r1": "billing"}, total_records=10, abstained=9, calibration_error=0.9)
        result = QualityGate().evaluate(bad, id_retention=0.1, label_churn=0.9)
        assert len(result.reasons) >= 4

    def test_low_id_retention_fails_even_when_the_labels_are_good(self) -> None:
        # This is the whole point of the gate: a taxonomy can be *accurate* and
        # still be a disaster if it renumbered everything an analyst bookmarked.
        result = QualityGate().evaluate(report(PERFECT), id_retention=0.1, label_churn=0.0)
        assert not result.passed
        assert any("id retention" in reason for reason in result.reasons)

    def test_high_label_churn_fails(self) -> None:
        result = QualityGate().evaluate(report(PERFECT), id_retention=1.0, label_churn=0.99)
        assert any("label churn" in reason for reason in result.reasons)

    def test_a_high_abstain_rate_fails(self) -> None:
        result = QualityGate().evaluate(report(PERFECT, total_records=10, abstained=9))
        assert any("abstain rate" in reason for reason in result.reasons)

    def test_poor_calibration_fails(self) -> None:
        result = QualityGate().evaluate(report(PERFECT, calibration_error=0.9))
        assert any("calibration error" in reason for reason in result.reasons)

    def test_no_golden_labels_warns_instead_of_failing(self) -> None:
        # A tenant that has never labelled anything is not a quality failure; the
        # honest answer is "unknown", surfaced as a warning.
        result = QualityGate().evaluate(build_report({}, {}))
        assert result.outcome is GateOutcome.WARN
        assert result.passed
        assert result.warnings

    def test_a_minimum_evaluated_count_can_be_demanded(self) -> None:
        result = QualityGate(min_evaluated=100).evaluate(report(PERFECT))
        assert not result.passed

    def test_a_low_judge_score_fails_when_samples_exist(self) -> None:
        gate = QualityGate(min_judge_score=0.9)
        assert not gate.evaluate(report(PERFECT, judge_scores=[0.1])).passed

    def test_a_judge_threshold_without_samples_only_warns(self) -> None:
        result = QualityGate(min_judge_score=0.9).evaluate(report(PERFECT))
        assert result.passed
        assert any("judge" in warning for warning in result.warnings)

    @pytest.mark.parametrize("value", [-0.5, 1.5])
    def test_thresholds_outside_the_unit_interval_are_rejected(self, value: float) -> None:
        with pytest.raises(ValidationError):
            QualityGate(min_macro_f1=value)

    def test_a_negative_minimum_evaluated_count_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            QualityGate(min_evaluated=-1)

    def test_the_result_serialises(self) -> None:
        payload = QualityGate().evaluate(report(PERFECT)).as_dict()
        assert payload["outcome"] == "pass"
        assert payload["passed"] is True

    def test_the_gate_serialises_its_thresholds(self) -> None:
        assert QualityGate().as_dict()["min_macro_f1"] == pytest.approx(0.45)
