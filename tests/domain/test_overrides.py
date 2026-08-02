"""Analyst overrides: conflict detection and deterministic replay."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from taxonomyforge.domain.errors import OverrideConflictError, ValidationError
from taxonomyforge.domain.model import NodeId, NodeOrigin, RecordId, TaxonomyNode, TenantId, Vector, VersionId
from taxonomyforge.domain.overrides import (
    Override,
    OverrideKind,
    apply_record_pins,
    detect_conflicts,
    replay,
)

TENANT = TenantId("acme")
VERSION = VersionId("v1")
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def node(node_id: str, label: str, values: list[float], *, size: int = 5, parent: str | None = None) -> TaxonomyNode:
    return TaxonomyNode(
        id=NodeId(node_id),
        label=label,
        centroid=Vector.of(values).normalized(),
        version_id=VERSION,
        size=size,
        parent_id=NodeId(parent) if parent else None,
        level=1 if parent else 0,
    )


NODES = (node("export", "Export fails", [1.0, 0.0, 0.0]), node("billing", "Billing issue", [0.0, 1.0, 0.0], size=9))


def override(kind: OverrideKind, *, seq: int = 0, **kwargs) -> Override:
    return Override(id=f"o{seq}", tenant_id=TENANT, kind=kind, created_at=T0 + timedelta(seconds=seq), **kwargs)


class TestOverrideValidation:
    def test_a_blank_id_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Override(
                id="  ", tenant_id=TENANT, kind=OverrideKind.BLOCK_NODE, created_at=T0, node_ids=(NodeId("export"),)
            )

    def test_pin_label_needs_a_label(self) -> None:
        with pytest.raises(ValidationError):
            override(OverrideKind.PIN_LABEL, node_ids=(NodeId("export"),))

    def test_pin_label_targets_exactly_one_node(self) -> None:
        with pytest.raises(ValidationError):
            override(OverrideKind.PIN_LABEL, node_ids=(NodeId("a"), NodeId("b")), label="X")

    def test_force_merge_needs_at_least_two_nodes(self) -> None:
        with pytest.raises(ValidationError):
            override(OverrideKind.FORCE_MERGE, node_ids=(NodeId("export"),))

    def test_force_merge_nodes_must_be_distinct(self) -> None:
        with pytest.raises(ValidationError):
            override(OverrideKind.FORCE_MERGE, node_ids=(NodeId("export"), NodeId("export")))

    def test_force_split_needs_at_least_two_children(self) -> None:
        with pytest.raises(ValidationError):
            override(OverrideKind.FORCE_SPLIT, node_ids=(NodeId("export"),), labels=("only",))

    def test_relabel_record_needs_a_record(self) -> None:
        with pytest.raises(ValidationError):
            override(OverrideKind.RELABEL_RECORD, node_ids=(NodeId("export"),))

    def test_naive_timestamps_are_coerced_to_utc(self) -> None:
        item = Override(
            id="o1",
            tenant_id=TENANT,
            kind=OverrideKind.BLOCK_NODE,
            created_at=datetime(2024, 1, 1),
            node_ids=(NodeId("export"),),
        )
        assert item.created_at.tzinfo is not None

    def test_it_serialises(self) -> None:
        payload = override(OverrideKind.PIN_LABEL, node_ids=(NodeId("export"),), label="Export").as_dict()
        assert payload["kind"] == "pin_label"
        assert payload["node_ids"] == ["export"]


class TestDetectConflicts:
    def test_two_different_pins_on_one_node_conflict(self) -> None:
        conflicts = detect_conflicts(
            [
                override(OverrideKind.PIN_LABEL, seq=1, node_ids=(NodeId("export"),), label="A"),
                override(OverrideKind.PIN_LABEL, seq=2, node_ids=(NodeId("export"),), label="B"),
            ]
        )
        assert len(conflicts) == 1

    def test_the_same_pin_applied_twice_is_not_a_conflict(self) -> None:
        # Idempotent re-application (a retried API call) must not be an error.
        conflicts = detect_conflicts(
            [
                override(OverrideKind.PIN_LABEL, seq=1, node_ids=(NodeId("export"),), label="A"),
                override(OverrideKind.PIN_LABEL, seq=2, node_ids=(NodeId("export"),), label="A"),
            ]
        )
        assert conflicts == ()

    def test_pinning_and_blocking_the_same_node_conflicts(self) -> None:
        conflicts = detect_conflicts(
            [
                override(OverrideKind.PIN_LABEL, seq=1, node_ids=(NodeId("export"),), label="A"),
                override(OverrideKind.BLOCK_NODE, seq=2, node_ids=(NodeId("export"),)),
            ]
        )
        assert conflicts

    def test_merging_and_splitting_the_same_node_conflicts(self) -> None:
        conflicts = detect_conflicts(
            [
                override(OverrideKind.FORCE_SPLIT, seq=1, node_ids=(NodeId("export"),), labels=("a", "b")),
                override(OverrideKind.FORCE_MERGE, seq=2, node_ids=(NodeId("export"), NodeId("billing"))),
            ]
        )
        assert conflicts

    def test_merging_one_node_into_two_groups_conflicts(self) -> None:
        conflicts = detect_conflicts(
            [
                override(OverrideKind.FORCE_MERGE, seq=1, node_ids=(NodeId("a"), NodeId("b"))),
                override(OverrideKind.FORCE_MERGE, seq=2, node_ids=(NodeId("a"), NodeId("c"))),
            ]
        )
        assert conflicts

    def test_independent_overrides_do_not_conflict(self) -> None:
        conflicts = detect_conflicts(
            [
                override(OverrideKind.PIN_LABEL, seq=1, node_ids=(NodeId("export"),), label="A"),
                override(OverrideKind.PIN_LABEL, seq=2, node_ids=(NodeId("billing"),), label="B"),
            ]
        )
        assert conflicts == ()

    def test_an_empty_log_has_no_conflicts(self) -> None:
        assert detect_conflicts([]) == ()


class TestReplay:
    def test_no_overrides_leaves_the_taxonomy_alone(self) -> None:
        result = replay(NODES, [])
        assert len(result.nodes) == 2
        assert result.applied == ()

    def test_a_pinned_label_survives_replay(self) -> None:
        # The core promise of overrides: an analyst's naming decision outlives
        # every future retrain that would otherwise rename the node.
        result = replay(NODES, [override(OverrideKind.PIN_LABEL, node_ids=(NodeId("export"),), label="CSV export")])
        pinned = {n.id.value: n for n in result.nodes}["export"]
        assert pinned.label == "CSV export"
        assert pinned.origin is NodeOrigin.MANUAL

    def test_a_blocked_node_disappears(self) -> None:
        result = replay(NODES, [override(OverrideKind.BLOCK_NODE, node_ids=(NodeId("export"),))])
        assert "export" not in {n.id.value for n in result.nodes}
        assert result.blocked_ids == ("export",)

    def test_blocking_a_parent_promotes_its_children_rather_than_deleting_them(self) -> None:
        nodes = (*NODES, node("child", "CSV export", [1.0, 0.1, 0.0], parent="export"))
        result = replay(nodes, [override(OverrideKind.BLOCK_NODE, node_ids=(NodeId("export"),))])
        child = {n.id.value: n for n in result.nodes}["child"]
        assert child.parent_id is None
        assert child.level == 0

    def test_a_forced_merge_keeps_the_largest_node_and_sums_the_sizes(self) -> None:
        result = replay(NODES, [override(OverrideKind.FORCE_MERGE, node_ids=(NodeId("export"), NodeId("billing")))])
        assert len(result.nodes) == 1
        assert result.nodes[0].id.value == "billing"
        assert result.nodes[0].size == 14

    def test_a_forced_split_creates_children_under_the_original(self) -> None:
        result = replay(
            NODES,
            [override(OverrideKind.FORCE_SPLIT, node_ids=(NodeId("export"),), labels=("CSV export", "PDF export"))],
        )
        children = [n for n in result.nodes if n.parent_id == NodeId("export")]
        assert len(children) == 2
        assert all(child.origin is NodeOrigin.MANUAL for child in children)

    def test_a_record_pin_is_recorded_rather_than_changing_the_tree(self) -> None:
        result = replay(
            NODES,
            [
                override(
                    OverrideKind.RELABEL_RECORD,
                    node_ids=(NodeId("billing"),),
                    record_id=RecordId("r1"),
                )
            ],
        )
        assert result.record_pins == {"r1": "billing"}
        assert len(result.nodes) == 2

    def test_an_override_on_a_vanished_node_is_skipped_with_a_reason(self) -> None:
        # A two-month-old pin on a deprecated theme must not be able to block
        # every future retrain.
        result = replay(NODES, [override(OverrideKind.PIN_LABEL, node_ids=(NodeId("ghost"),), label="X")])
        assert result.applied == ()
        assert "ghost" in result.skipped[0][1]

    def test_replay_is_ordered_by_time_not_by_input_order(self) -> None:
        later = override(OverrideKind.PIN_LABEL, seq=9, node_ids=(NodeId("export"),), label="Later")
        earlier = override(OverrideKind.PIN_LABEL, seq=1, node_ids=(NodeId("billing"),), label="Earlier")
        result = replay(NODES, [later, earlier])
        assert result.applied == ("o1", "o9")

    def test_replay_is_deterministic(self) -> None:
        log = [
            override(OverrideKind.PIN_LABEL, seq=1, node_ids=(NodeId("export"),), label="A"),
            override(OverrideKind.FORCE_SPLIT, seq=2, node_ids=(NodeId("billing"),), labels=("x", "y")),
        ]
        first = replay(NODES, log)
        second = replay(NODES, log)
        assert sorted(n.id.value for n in first.nodes) == sorted(n.id.value for n in second.nodes)

    def test_strict_replay_refuses_a_conflicting_log(self) -> None:
        log = [
            override(OverrideKind.PIN_LABEL, seq=1, node_ids=(NodeId("export"),), label="A"),
            override(OverrideKind.PIN_LABEL, seq=2, node_ids=(NodeId("export"),), label="B"),
        ]
        with pytest.raises(OverrideConflictError):
            replay(NODES, log, strict=True)

    def test_lenient_replay_skips_the_conflicting_override_instead(self) -> None:
        # A background retrain must not die because of an old contradiction; it
        # applies what it can and records what it could not.
        log = [
            override(OverrideKind.PIN_LABEL, seq=1, node_ids=(NodeId("export"),), label="A"),
            override(OverrideKind.PIN_LABEL, seq=2, node_ids=(NodeId("export"),), label="B"),
        ]
        result = replay(NODES, log, strict=False)
        assert result.applied == ("o1",)
        assert result.skipped

    def test_the_result_serialises(self) -> None:
        payload = replay(NODES, [override(OverrideKind.BLOCK_NODE, node_ids=(NodeId("export"),))]).as_dict()
        assert payload["blocked_ids"] == ["export"]


class TestApplyRecordPins:
    def test_a_pin_beats_the_classifier(self) -> None:
        assert apply_record_pins({"r1": "export"}, {"r1": "billing"}) == {"r1": "billing"}

    def test_unpinned_records_are_untouched(self) -> None:
        assert apply_record_pins({"r1": "export"}, {"r2": "billing"})["r1"] == "export"

    def test_the_input_mapping_is_not_mutated(self) -> None:
        original = {"r1": "export"}
        apply_record_pins(original, {"r1": "billing"})
        assert original == {"r1": "export"}
