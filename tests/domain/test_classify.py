"""Classification and abstention."""

from __future__ import annotations

import numpy as np
import pytest

from taxonomyforge.domain.classify import (
    ClassifierConfig,
    abstain_rate,
    assignment_map,
    classify_matrix,
    classify_records,
    confidence_from,
    coverage,
    node_histogram,
)
from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.model import NodeId, RecordId, TaxonomyNode, Vector, VersionId

VERSION = VersionId("v1")


def node(node_id: str, values: list[float]) -> TaxonomyNode:
    return TaxonomyNode(id=NodeId(node_id), label=node_id, centroid=Vector.of(values).normalized(), version_id=VERSION)


NODES = (node("export", [1.0, 0.0, 0.0]), node("billing", [0.0, 1.0, 0.0]), node("login", [0.0, 0.0, 1.0]))


class TestClassifierConfig:
    @pytest.mark.parametrize("threshold", [-1.5, 1.2])
    def test_a_score_threshold_outside_the_cosine_range_is_rejected(self, threshold: float) -> None:
        # The threshold is compared against a cosine, so [-1, 1] is the only
        # meaningful range; anything else is a configuration mistake.
        with pytest.raises(ValidationError):
            ClassifierConfig(score_threshold=threshold)

    def test_a_negative_margin_threshold_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ClassifierConfig(margin_threshold=-0.5)


class TestConfidenceFrom:
    def test_a_perfect_unambiguous_match_is_maximally_confident(self) -> None:
        assert confidence_from(1.0, 1.0) == pytest.approx(1.0)

    def test_a_perfect_opposite_is_minimally_confident(self) -> None:
        assert confidence_from(-1.0, 0.0) == pytest.approx(0.0)

    def test_a_narrow_margin_discounts_a_high_score(self) -> None:
        # Two nodes that fit equally well means the answer is a coin flip, and
        # the confidence must say so even though the raw similarity is high.
        assert confidence_from(0.9, 0.001) < confidence_from(0.9, 0.5)

    def test_confidence_always_lands_in_the_unit_interval(self) -> None:
        for score in (-2.0, -0.3, 0.0, 0.7, 2.0):
            assert 0.0 <= confidence_from(score, 0.1) <= 1.0


class TestClassifyMatrix:
    def test_the_best_node_comes_first(self) -> None:
        order, scores, _margins = classify_matrix(np.array([[1.0, 0.0, 0.0]]), NODES)
        assert NODES[int(order[0][0])].id == NodeId("export")
        assert scores[0][0] == pytest.approx(1.0)

    def test_top_k_is_clamped_to_the_taxonomy_size(self) -> None:
        order, _scores, _margins = classify_matrix(np.array([[1.0, 0.0, 0.0]]), NODES, top_k=99)
        assert order.shape[1] == len(NODES)

    def test_a_single_node_taxonomy_uses_the_score_as_the_margin(self) -> None:
        # There is no runner-up to subtract, so the margin degenerates to the
        # score itself rather than to zero (which would abstain on everything).
        _order, _scores, margins = classify_matrix(np.array([[1.0, 0.0, 0.0]]), NODES[:1])
        assert margins[0] == pytest.approx(1.0)

    def test_an_empty_taxonomy_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            classify_matrix(np.array([[1.0, 0.0, 0.0]]), [])


class TestClassifyRecords:
    def test_records_land_in_the_nearest_node(self) -> None:
        decisions = classify_records(
            [RecordId("r1"), RecordId("r2")],
            [Vector.of([1.0, 0.0, 0.0]), Vector.of([0.0, 1.0, 0.0])],
            NODES,
        )
        assert [d.assignment.node_id.value for d in decisions] == ["export", "billing"]

    def test_no_records_means_no_decisions(self) -> None:
        assert classify_records([], [], NODES) == ()

    def test_mismatched_ids_and_vectors_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            classify_records([RecordId("r1")], [], NODES)

    def test_an_ambiguous_record_abstains_and_names_no_node(self) -> None:
        # Exactly between two nodes: guessing would be worse than saying so, and
        # the refusal must not leave a node id behind for someone to trust.
        decisions = classify_records(
            [RecordId("r1")],
            [Vector.of([1.0, 1.0, 0.0]).normalized()],
            NODES,
            config=ClassifierConfig(score_threshold=0.1, margin_threshold=0.2),
        )
        assert decisions[0].abstained
        assert decisions[0].assignment.node_id is None
        # ...but the candidate it would have picked is still there to explain it.
        assert decisions[0].candidates[0].node_id.value in {"export", "billing"}

    def test_a_weak_match_abstains(self) -> None:
        # A record about none of the themes: the best node is barely related, so
        # the score gate fires even though the margin is comfortable.
        decisions = classify_records(
            [RecordId("r1")],
            [Vector.of([0.2, 0.05, 0.05]).normalized()],
            NODES,
            config=ClassifierConfig(score_threshold=0.95, margin_threshold=0.0),
        )
        assert decisions[0].abstained

    def test_abstention_can_be_switched_off(self) -> None:
        decisions = classify_records(
            [RecordId("r1")],
            [Vector.of([1.0, 1.0, 0.0]).normalized()],
            NODES,
            config=ClassifierConfig(score_threshold=0.99, margin_threshold=0.99, allow_abstain=False),
        )
        assert not decisions[0].abstained

    def test_candidates_are_ranked_best_first(self) -> None:
        decisions = classify_records([RecordId("r1")], [Vector.of([1.0, 0.2, 0.0])], NODES)
        scores = [candidate.score for candidate in decisions[0].candidates]
        assert scores == sorted(scores, reverse=True)

    def test_a_zero_vector_does_not_produce_nan(self) -> None:
        decisions = classify_records([RecordId("r1")], [Vector.zeros(3)], NODES)
        assert all(np.isfinite(candidate.score) for candidate in decisions[0].candidates)

    def test_a_decision_serialises(self) -> None:
        payload = classify_records([RecordId("r1")], [Vector.of([1.0, 0.0, 0.0])], NODES)[0].as_dict()
        assert payload["record_id"] == "r1"
        assert payload["candidates"]


class TestAggregates:
    def _decisions(self):
        return classify_records(
            [RecordId("r1"), RecordId("r2")],
            [Vector.of([1.0, 0.0, 0.0]), Vector.of([1.0, 1.0, 0.0]).normalized()],
            NODES,
            config=ClassifierConfig(score_threshold=0.1, margin_threshold=0.2),
        )

    def test_abstain_rate_and_coverage_are_complements(self) -> None:
        decisions = self._decisions()
        assert abstain_rate(decisions) + coverage(decisions) == pytest.approx(1.0)

    def test_no_decisions_means_no_abstentions(self) -> None:
        assert abstain_rate([]) == 0.0

    def test_the_assignment_map_excludes_abstentions_by_default(self) -> None:
        # An abstention is not an answer, so feeding it to the ARI or the quality
        # gate as one would inflate both.
        mapping = assignment_map(self._decisions())
        assert "r2" not in mapping
        assert "r1" in mapping

    def test_abstentions_can_be_included_on_request(self) -> None:
        assert len(assignment_map(self._decisions(), include_abstained=True)) == 2

    def test_the_histogram_counts_confident_assignments_per_node(self) -> None:
        histogram = node_histogram(self._decisions())
        assert histogram["export"] >= 1
