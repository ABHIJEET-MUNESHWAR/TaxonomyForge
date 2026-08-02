"""Incremental evolution: the module that makes retraining safe.

Every test here is really asking one question in a different way: *after a
retrain, does the thing an analyst bookmarked still exist under the same id?*
That is the property that separates a taxonomy service from a clustering script.
"""

from __future__ import annotations

import numpy as np
import pytest

from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.evolution import (
    ProposalKind,
    adjusted_rand_index,
    centroid_drift,
    diff_versions,
    greedy_match,
)
from taxonomyforge.domain.model import (
    NodeId,
    NodeOrigin,
    TaxonomyNode,
    TaxonomyVersion,
    TenantId,
    Vector,
    VersionId,
    VersionStatus,
)

V1, V2 = VersionId("v1"), VersionId("v2")


def node(node_id: str, label: str, values: list[float], *, version: VersionId = V1, size: int = 5) -> TaxonomyNode:
    return TaxonomyNode(
        id=NodeId(node_id),
        label=label,
        centroid=Vector.of(values).normalized(),
        version_id=version,
        size=size,
    )


def version(nodes: tuple[TaxonomyNode, ...]) -> TaxonomyVersion:
    return TaxonomyVersion(id=V1, tenant_id=TenantId("acme"), nodes=nodes, status=VersionStatus.PROMOTED)


class TestGreedyMatch:
    def test_the_best_pairs_are_taken_first(self) -> None:
        similarity = np.array([[0.9, 0.1], [0.2, 0.8]])
        assert greedy_match(similarity, 0.5) == [(0, 0, 0.9), (1, 1, 0.8)]

    def test_matching_is_one_to_one(self) -> None:
        # Two old nodes both look like one candidate; only the better one may
        # claim it, or two live themes would collapse onto a single id.
        matched = greedy_match(np.array([[0.9, 0.1], [0.85, 0.1]]), 0.5)
        assert len({column for _row, column, _score in matched}) == len(matched)
        assert matched[0][0] == 0

    def test_pairs_below_the_threshold_are_not_matched(self) -> None:
        assert greedy_match(np.array([[0.2, 0.1], [0.1, 0.2]]), 0.5) == []

    def test_an_empty_matrix_matches_nothing(self) -> None:
        assert greedy_match(np.zeros((0, 0)), 0.5) == []


class TestAdjustedRandIndex:
    def test_identical_partitions_score_one(self) -> None:
        partition = {"r1": "a", "r2": "a", "r3": "b", "r4": "b"}
        assert adjusted_rand_index(partition, partition) == pytest.approx(1.0)

    def test_relabelled_partitions_still_score_one(self) -> None:
        # ARI is invariant to label permutation, which is exactly why it is the
        # right measure for "did the grouping change" across retrains.
        left = {"r1": "a", "r2": "a", "r3": "b", "r4": "b"}
        right = {"r1": "x", "r2": "x", "r3": "y", "r4": "y"}
        assert adjusted_rand_index(left, right) == pytest.approx(1.0)

    def test_a_completely_different_partition_scores_near_zero(self) -> None:
        left = {"r1": "a", "r2": "a", "r3": "b", "r4": "b"}
        right = {"r1": "a", "r2": "b", "r3": "a", "r4": "b"}
        assert adjusted_rand_index(left, right) < 0.1

    def test_only_the_records_both_partitions_cover_are_compared(self) -> None:
        # A retrain sees new records the previous version never labelled; those
        # cannot count for or against agreement.
        left = {"r1": "a", "r2": "a", "r3": "b", "r4": "b"}
        right = {**left, "r9": "z"}
        assert adjusted_rand_index(left, right) == pytest.approx(1.0)

    def test_empty_partitions_score_zero(self) -> None:
        assert adjusted_rand_index({}, {}) == 0.0

    def test_a_single_shared_record_agrees_trivially(self) -> None:
        assert adjusted_rand_index({"r1": "a"}, {"r1": "z"}) == 1.0


class TestCentroidDrift:
    def test_an_unmoved_node_has_no_drift(self) -> None:
        left = node("n1", "A", [1.0, 0.0])
        assert centroid_drift(left, left) == pytest.approx(0.0)

    def test_a_perpendicular_move_drifts_by_one(self) -> None:
        assert centroid_drift(node("n1", "A", [1.0, 0.0]), node("n2", "A", [0.0, 1.0])) == pytest.approx(1.0)


class TestFirstEverInduction:
    def test_with_no_previous_version_everything_is_new(self) -> None:
        candidates = (node("c1", "Export fails", [1.0, 0.0]), node("c2", "Login crash", [0.0, 1.0]))
        plan = diff_versions(None, candidates, V2)
        assert plan.counts()["new"] == 2
        assert plan.stability.id_retention == 1.0  # nothing was there to lose

    def test_an_empty_previous_version_behaves_the_same(self) -> None:
        plan = diff_versions(version(()), (node("c1", "A", [1.0, 0.0]),), V2)
        assert plan.counts()["new"] == 1

    def test_nodes_are_stamped_with_the_new_version(self) -> None:
        plan = diff_versions(None, (node("c1", "A", [1.0, 0.0]),), V2)
        assert plan.nodes[0].version_id == V2


class TestIdStability:
    def test_an_unchanged_theme_keeps_its_id_and_label(self) -> None:
        previous = version((node("stable-1", "Export fails", [1.0, 0.0, 0.0]),))
        candidates = (node("fresh-9", "Export fails", [0.99, 0.1, 0.0], version=V2),)
        plan = diff_versions(previous, candidates, V2)
        assert plan.nodes[0].id == NodeId("stable-1")
        assert plan.nodes[0].origin is NodeOrigin.CARRIED
        assert plan.counts()["match"] == 1

    def test_a_renamed_theme_keeps_its_id(self) -> None:
        # This is the single most valuable behaviour in the service: a better
        # label must never cost the analyst their saved view.
        previous = version((node("stable-1", "Export fails", [1.0, 0.0, 0.0]),))
        candidates = (node("fresh-9", "CSV export times out", [0.99, 0.1, 0.0], version=V2),)
        plan = diff_versions(previous, candidates, V2)
        assert plan.nodes[0].id == NodeId("stable-1")
        assert plan.nodes[0].label == "CSV export times out"
        assert plan.nodes[0].origin is NodeOrigin.RENAMED
        assert plan.stability.label_churn == pytest.approx(1.0)

    def test_a_genuinely_new_theme_gets_a_new_id(self) -> None:
        previous = version((node("stable-1", "Export fails", [1.0, 0.0, 0.0]),))
        candidates = (
            node("fresh-1", "Export fails", [0.99, 0.1, 0.0], version=V2),
            node("fresh-2", "Login crash", [0.0, 0.0, 1.0], version=V2),
        )
        plan = diff_versions(previous, candidates, V2)
        assert plan.counts()["new"] == 1
        assert {n.id.value for n in plan.nodes} == {"stable-1", "fresh-2"}

    def test_a_vanished_theme_is_deprecated_not_silently_dropped(self) -> None:
        previous = version(
            (node("keep-1", "Export fails", [1.0, 0.0, 0.0]), node("gone-1", "Fax support", [0.0, 1.0, 0.0]))
        )
        candidates = (node("fresh-1", "Export fails", [0.99, 0.1, 0.0], version=V2),)
        plan = diff_versions(previous, candidates, V2, match_threshold=0.95, merge_threshold=0.95)
        assert plan.counts()["deprecate"] == 1
        assert plan.of_kind(ProposalKind.DEPRECATE)[0].old_ids == (NodeId("gone-1"),)

    def test_retention_is_the_share_of_old_ids_that_survived(self) -> None:
        previous = version((node("a", "Export fails", [1.0, 0.0, 0.0]), node("b", "Login crash", [0.0, 1.0, 0.0])))
        candidates = (
            node("x", "Export fails", [1.0, 0.0, 0.0], version=V2),
            node("y", "Login crash", [0.0, 1.0, 0.0], version=V2),
        )
        plan = diff_versions(previous, candidates, V2)
        assert plan.stability.id_retention == pytest.approx(1.0)

    def test_repeated_retrains_on_the_same_data_are_a_fixed_point(self) -> None:
        # Idempotence under a no-op retrain: run it twice, nothing moves.
        previous = version((node("a", "Export fails", [1.0, 0.0, 0.0]),))
        candidates = (node("x", "Export fails", [1.0, 0.0, 0.0], version=V2),)
        first = diff_versions(previous, candidates, V2)
        second = diff_versions(previous, first.nodes, V2)
        assert [n.id for n in first.nodes] == [n.id for n in second.nodes]


class TestSplitAndMerge:
    def test_a_theme_that_splits_yields_derived_ids_under_the_parent(self) -> None:
        previous = version((node("parent-1", "Export problems", [1.0, 0.0, 0.0]),))
        candidates = (
            node("f1", "CSV export fails", [0.98, 0.15, 0.0], version=V2),
            node("f2", "PDF export fails", [0.95, 0.0, 0.3], version=V2),
        )
        plan = diff_versions(previous, candidates, V2, match_threshold=0.9, split_threshold=0.5)
        assert plan.counts()["split"] == 1
        split = plan.of_kind(ProposalKind.SPLIT)[0]
        assert split.old_ids == (NodeId("parent-1"),)
        assert split.assigned_id.value.startswith("parent-1")

    def test_two_themes_that_merge_keep_the_surviving_id(self) -> None:
        previous = version(
            (
                node("keep-1", "CSV export fails", [1.0, 0.05, 0.0]),
                node("absorbed-1", "PDF export fails", [0.97, 0.2, 0.0]),
            )
        )
        candidates = (node("f1", "Export fails", [1.0, 0.1, 0.0], version=V2),)
        plan = diff_versions(previous, candidates, V2, match_threshold=0.9, merge_threshold=0.5)
        assert plan.counts()["merge"] == 1
        merge = plan.of_kind(ProposalKind.MERGE)[0]
        assert NodeId("absorbed-1") in merge.old_ids
        assert plan.nodes[0].origin is NodeOrigin.MERGED

    def test_a_merge_does_not_also_report_a_deprecation(self) -> None:
        # An absorbed node is accounted for; counting it as deprecated too would
        # double-count the churn an operator sees.
        previous = version(
            (
                node("keep-1", "CSV export fails", [1.0, 0.05, 0.0]),
                node("absorbed-1", "PDF export fails", [0.97, 0.2, 0.0]),
            )
        )
        candidates = (node("f1", "Export fails", [1.0, 0.1, 0.0], version=V2),)
        plan = diff_versions(previous, candidates, V2, match_threshold=0.9, merge_threshold=0.5)
        assert plan.counts()["deprecate"] == 0


class TestParentRewriting:
    def test_a_childs_parent_link_follows_the_carried_id(self) -> None:
        # If the parent's id is carried over but the child still points at the
        # freshly generated one, the version invariant rejects the whole thing.
        previous = version((node("stable-parent", "Export problems", [1.0, 0.0, 0.0]),))
        parent = TaxonomyNode(
            id=NodeId("fresh-parent"),
            label="Export problems",
            centroid=Vector.of([1.0, 0.0, 0.0]),
            version_id=V2,
        )
        child = TaxonomyNode(
            id=NodeId("fresh-child"),
            label="CSV export fails",
            centroid=Vector.of([0.0, 1.0, 0.0]),
            version_id=V2,
            parent_id=NodeId("fresh-parent"),
            level=1,
        )
        plan = diff_versions(previous, (parent, child), V2, match_threshold=0.9, split_threshold=0.9)
        rewritten = {n.label: n for n in plan.nodes}
        assert rewritten["Export problems"].id == NodeId("stable-parent")
        assert rewritten["CSV export fails"].parent_id == NodeId("stable-parent")
        # And the result is a legal version, which is the real assertion.
        TaxonomyVersion(id=V2, tenant_id=TenantId("acme"), nodes=plan.nodes)


class TestValidation:
    @pytest.mark.parametrize("threshold", [-0.2, 1.4])
    def test_a_match_threshold_outside_the_unit_interval_is_rejected(self, threshold: float) -> None:
        with pytest.raises(ValidationError):
            diff_versions(None, (), V2, match_threshold=threshold)

    def test_a_split_threshold_above_the_match_threshold_is_rejected(self) -> None:
        # It would make "this is a split of X" easier to satisfy than "this is
        # X", which is incoherent.
        with pytest.raises(ValidationError):
            diff_versions(None, (), V2, match_threshold=0.5, split_threshold=0.9)


class TestReporting:
    def test_the_plan_serialises_with_its_counts(self) -> None:
        plan = diff_versions(None, (node("c1", "A", [1.0, 0.0]),), V2)
        payload = plan.as_dict()
        assert payload["counts"]["new"] == 1
        assert "stability" in payload

    def test_ari_is_computed_when_assignments_are_supplied(self) -> None:
        previous = version((node("a", "Export fails", [1.0, 0.0, 0.0]),))
        candidates = (node("x", "Export fails", [1.0, 0.0, 0.0], version=V2),)
        plan = diff_versions(
            previous,
            candidates,
            V2,
            previous_assignments={"r1": "a", "r2": "a", "r3": "b", "r4": "b"},
            candidate_assignments={"r1": "x", "r2": "x", "r3": "y", "r4": "y"},
        )
        assert plan.stability.adjusted_rand_index == pytest.approx(1.0)

    def test_ari_defaults_to_zero_without_assignments(self) -> None:
        previous = version((node("a", "A", [1.0, 0.0]),))
        plan = diff_versions(previous, (node("x", "A", [1.0, 0.0], version=V2),), V2)
        assert plan.stability.adjusted_rand_index == 0.0

    def test_drift_is_recorded_for_every_carried_node(self) -> None:
        previous = version((node("a", "Export fails", [1.0, 0.0, 0.0]),))
        candidates = (node("x", "Export fails", [0.9, 0.4, 0.0], version=V2),)
        plan = diff_versions(previous, candidates, V2)
        assert plan.drifts
        assert plan.stability.max_centroid_drift > 0.0

    def test_proposal_kinds_declare_whether_they_preserve_an_id(self) -> None:
        assert ProposalKind.MATCH.preserves_id
        assert ProposalKind.RENAME.preserves_id
        assert not ProposalKind.NEW.preserves_id
        assert not ProposalKind.DEPRECATE.preserves_id
