"""Stable ids, agglomeration and hierarchy construction."""

from __future__ import annotations

import numpy as np
import pytest

from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.hierarchy import (
    LeafSpec,
    agglomerate,
    build_hierarchy,
    parent_label,
    slugify,
    stable_node_id,
)
from taxonomyforge.domain.model import Vector, VersionId

VERSION = VersionId("v1")


def leaf(label: str, values: list[float], size: int = 5, description: str = "d") -> LeafSpec:
    return LeafSpec(label=label, description=description, centroid=Vector.of(values).normalized(), size=size)


class TestSlugify:
    def test_spaces_and_case_become_a_hyphenated_slug(self) -> None:
        assert slugify("CSV Export Fails") == "csv-export-fails"

    def test_accents_are_folded_to_ascii(self) -> None:
        assert slugify("Café crash") == "cafe-crash"

    def test_punctuation_collapses_rather_than_doubling_hyphens(self) -> None:
        assert "--" not in slugify("billing --- charged!! twice")

    def test_a_label_with_no_ascii_content_slugifies_to_nothing(self) -> None:
        assert slugify("日本語") == ""

    def test_long_labels_are_truncated_without_a_trailing_hyphen(self) -> None:
        assert not slugify("word " * 40).endswith("-")


class TestStableNodeId:
    def test_the_same_label_always_gives_the_same_id(self) -> None:
        assert stable_node_id("Export fails") == stable_node_id("Export fails")

    def test_different_labels_give_different_ids(self) -> None:
        assert stable_node_id("Export fails") != stable_node_id("Billing double charge")

    def test_labels_sharing_a_truncated_slug_still_differ(self) -> None:
        # The digest is taken over the full label precisely so truncation cannot
        # collide two genuinely different themes onto one id.
        long_a = "export fails when the report is very large and the account is old"
        long_b = "export fails when the report is very large and the account is new"
        assert stable_node_id(long_a) != stable_node_id(long_b)

    def test_a_non_latin_label_still_produces_a_valid_id(self) -> None:
        assert stable_node_id("日本語").value

    def test_the_salt_changes_the_id(self) -> None:
        assert stable_node_id("Export", salt="acme") != stable_node_id("Export", salt="globex")

    def test_a_prefix_is_carried_into_the_id(self) -> None:
        assert stable_node_id("Export", prefix="grp").value.startswith("grp-")


class TestAgglomerate:
    def test_near_identical_centroids_merge(self) -> None:
        centroids = np.array([[1.0, 0.0], [0.999, 0.044], [0.0, 1.0]])
        groups = agglomerate(centroids, threshold=0.9, max_children=8)
        assert any(group.size == 2 for group in groups)

    def test_orthogonal_centroids_stay_apart(self) -> None:
        groups = agglomerate(np.eye(3), threshold=0.6, max_children=8)
        assert len(groups) == 3

    def test_a_threshold_of_zero_merges_everything_it_is_allowed_to(self) -> None:
        groups = agglomerate(np.eye(4), threshold=0.0, max_children=8)
        assert len(groups) == 1

    def test_max_children_caps_the_fan_out(self) -> None:
        centroids = np.tile(np.array([1.0, 0.0, 0.0]), (6, 1))
        groups = agglomerate(centroids, threshold=0.1, max_children=2)
        assert max(group.size for group in groups) <= 2

    def test_it_is_deterministic(self) -> None:
        centroids = np.array([[1.0, 0.0], [0.98, 0.19], [0.0, 1.0], [0.19, 0.98]])
        first = agglomerate(centroids, threshold=0.8)
        second = agglomerate(centroids, threshold=0.8)
        assert [group.members for group in first] == [group.members for group in second]

    def test_no_centroids_gives_no_groups(self) -> None:
        assert agglomerate(np.zeros((0, 3))) == ()

    def test_one_centroid_gives_one_group(self) -> None:
        assert len(agglomerate(np.array([[1.0, 0.0]]))) == 1

    @pytest.mark.parametrize("threshold", [-0.1, 1.5])
    def test_a_threshold_outside_the_unit_interval_is_rejected(self, threshold: float) -> None:
        with pytest.raises(ValidationError):
            agglomerate(np.eye(3), threshold=threshold)

    def test_a_non_positive_fan_out_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            agglomerate(np.eye(3), max_children=0)


class TestParentLabel:
    def test_shared_words_become_the_parent_name(self) -> None:
        children = [leaf("export fails csv", [1.0, 0.0]), leaf("export fails pdf", [0.9, 0.1])]
        assert parent_label(children) == "export fails"

    def test_a_lone_child_lends_its_own_label(self) -> None:
        assert parent_label([leaf("export fails", [1.0, 0.0])]) == "export fails"

    def test_with_nothing_shared_the_largest_child_wins(self) -> None:
        # Better a real label from a real cluster than an invented umbrella term.
        children = [leaf("billing charge", [1.0, 0.0], size=2), leaf("login crash", [0.0, 1.0], size=9)]
        assert parent_label(children) == "login crash"

    def test_no_children_is_a_caller_bug(self) -> None:
        with pytest.raises(ValidationError):
            parent_label([])


class TestBuildHierarchy:
    def test_unrelated_leaves_become_flat_roots(self) -> None:
        leaves = [leaf("export fails", [1.0, 0.0, 0.0]), leaf("login crash", [0.0, 1.0, 0.0])]
        hierarchy = build_hierarchy(leaves, VERSION, threshold=0.8)
        assert hierarchy.depth == 1
        assert all(node.is_root for node in hierarchy.nodes)

    def test_related_leaves_gain_a_parent(self) -> None:
        leaves = [leaf("export fails csv", [1.0, 0.02, 0.0]), leaf("export fails pdf", [1.0, 0.0, 0.02])]
        hierarchy = build_hierarchy(leaves, VERSION, threshold=0.5)
        assert hierarchy.depth == 2
        assert len(hierarchy.parent_ids) == 1

    def test_every_leaf_gets_an_id_in_input_order(self) -> None:
        leaves = [leaf("a b", [1.0, 0.0]), leaf("c d", [0.0, 1.0]), leaf("a e", [0.9, 0.1])]
        hierarchy = build_hierarchy(leaves, VERSION, threshold=0.7)
        assert len(hierarchy.leaf_ids) == len(leaves)
        assert len(set(hierarchy.leaf_ids)) == len(leaves)

    def test_a_single_leaf_group_does_not_get_a_pointless_parent(self) -> None:
        hierarchy = build_hierarchy([leaf("only theme", [1.0, 0.0])], VERSION, threshold=0.9)
        assert hierarchy.parent_ids == ()
        assert hierarchy.depth == 1

    def test_no_leaves_gives_an_empty_hierarchy(self) -> None:
        hierarchy = build_hierarchy([], VERSION)
        assert hierarchy.nodes == ()
        assert hierarchy.depth == 0

    def test_ids_are_reproducible_across_builds(self) -> None:
        leaves = [leaf("export fails", [1.0, 0.0]), leaf("login crash", [0.0, 1.0])]
        first = build_hierarchy(leaves, VERSION, threshold=0.8)
        second = build_hierarchy(leaves, VersionId("v2"), threshold=0.8)
        assert first.leaf_ids == second.leaf_ids

    def test_the_salt_isolates_tenants_from_each_other(self) -> None:
        # Two tenants that happen to have the same theme must not share node ids.
        leaves = [leaf("export fails", [1.0, 0.0])]
        acme = build_hierarchy(leaves, VERSION, salt="acme")
        globex = build_hierarchy(leaves, VERSION, salt="globex")
        assert acme.leaf_ids != globex.leaf_ids

    def test_every_node_belongs_to_the_requested_version(self) -> None:
        hierarchy = build_hierarchy([leaf("a", [1.0, 0.0]), leaf("b", [0.0, 1.0])], VERSION)
        assert all(node.version_id == VERSION for node in hierarchy.nodes)

    def test_as_dict_summarises_the_tree(self) -> None:
        leaves = [leaf("export fails csv", [1.0, 0.02]), leaf("export fails pdf", [1.0, 0.0])]
        payload = build_hierarchy(leaves, VERSION, threshold=0.5).as_dict()
        assert payload["leaves"] == 2
        assert payload["parents"] == 1

    def test_duplicate_labels_do_not_produce_duplicate_nodes(self) -> None:
        # Two clusters can converge on the same label; the version invariant
        # forbids duplicate ids, so they must be de-duplicated here.
        leaves = [leaf("export fails", [1.0, 0.0]), leaf("export fails", [1.0, 0.0])]
        hierarchy = build_hierarchy(leaves, VERSION, threshold=0.99)
        ids = [node.id.value for node in hierarchy.nodes]
        assert len(ids) == len(set(ids))
