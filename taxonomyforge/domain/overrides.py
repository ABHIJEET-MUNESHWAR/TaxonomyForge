"""Analyst overrides as first-class, replayable facts.

The naive design is to let an analyst edit the taxonomy in place. It works right
up to the next retrain, which throws the edit away - and the analyst learns that
their corrections do not stick, so they stop making them, and the feedback loop
that makes the taxonomy actually good dies.

So an override is never a mutation. It is an immutable, ordered record of an
*intent*:

    PIN_LABEL      this node is called this, whatever the labeller says
    FORCE_MERGE    these nodes are one theme
    FORCE_SPLIT    this node is really several themes
    BLOCK_NODE     this theme should not exist
    RELABEL_RECORD this specific record belongs to this node

Induction runs unsupervised, and then the whole override log is **replayed** on
top of the result, in `created_at` order, every single time. The machine gets to
propose; the human always gets the last word, permanently and for free.

Replay is deterministic and total: applying the same log to the same induced
taxonomy always yields the same final taxonomy, which is what makes the whole
pipeline reproducible end to end. Conflicts (two pins on one node, a merge into
a blocked node, a cycle of merges) are *detected and reported*, never resolved by
silent last-write-wins.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

from .errors import OverrideConflictError, ValidationError
from .hierarchy import stable_node_id
from .model import NodeId, NodeOrigin, RecordId, TaxonomyNode, TenantId, centroid_of


class OverrideKind(str, Enum):
    PIN_LABEL = "pin_label"
    FORCE_MERGE = "force_merge"
    FORCE_SPLIT = "force_split"
    BLOCK_NODE = "block_node"
    RELABEL_RECORD = "relabel_record"


@dataclass(frozen=True, slots=True)
class Override:
    """One analyst decision. Immutable and independently replayable."""

    id: str
    tenant_id: TenantId
    kind: OverrideKind
    created_at: datetime
    author: str = "analyst"
    node_ids: tuple[NodeId, ...] = ()
    record_id: RecordId | None = None
    label: str = ""
    labels: tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValidationError("an override needs an id")
        if self.created_at.tzinfo is None:
            object.__setattr__(self, "created_at", self.created_at.replace(tzinfo=UTC))
        if self.kind is OverrideKind.PIN_LABEL:
            self._require(len(self.node_ids) == 1, "pin_label targets exactly one node")
            self._require(bool(self.label.strip()), "pin_label needs a label")
        elif self.kind is OverrideKind.FORCE_MERGE:
            self._require(len(self.node_ids) >= 2, "force_merge needs at least two nodes")
            self._require(len(set(self.node_ids)) == len(self.node_ids), "force_merge nodes must be distinct")
        elif self.kind is OverrideKind.FORCE_SPLIT:
            self._require(len(self.node_ids) == 1, "force_split targets exactly one node")
            self._require(len(self.labels) >= 2, "force_split needs at least two child labels")
        elif self.kind is OverrideKind.BLOCK_NODE:
            self._require(len(self.node_ids) == 1, "block_node targets exactly one node")
        else:
            self._require(self.record_id is not None, "relabel_record needs a record id")
            self._require(len(self.node_ids) == 1, "relabel_record targets exactly one node")

    @staticmethod
    def _require(condition: bool, message: str) -> None:
        if not condition:
            raise ValidationError(message)

    @property
    def sort_key(self) -> tuple[datetime, str]:
        """Total order. The id breaks ties so replay is stable to the microsecond."""
        return (self.created_at, self.id)

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "tenant_id": self.tenant_id.value,
            "kind": self.kind.value,
            "created_at": self.created_at.isoformat(),
            "author": self.author,
            "node_ids": [node_id.value for node_id in self.node_ids],
            "record_id": self.record_id.value if self.record_id else None,
            "label": self.label,
            "labels": list(self.labels),
            "note": self.note,
        }


@dataclass(frozen=True, slots=True)
class Conflict:
    """A pair of overrides that cannot both be honoured."""

    left: str
    right: str
    reason: str

    def as_dict(self) -> dict[str, object]:
        return {"left": self.left, "right": self.right, "reason": self.reason}


def detect_conflicts(overrides: Iterable[Override]) -> tuple[Conflict, ...]:
    """Find contradictions *before* replay mutates anything.

    Checked here rather than during replay so a conflicting log can be rejected
    at write time with a precise message, instead of producing a half-applied
    taxonomy that nobody can explain.
    """
    ordered = sorted(overrides, key=lambda override: override.sort_key)
    conflicts: list[Conflict] = []
    pins: dict[str, Override] = {}
    blocked: dict[str, Override] = {}
    merged_into: dict[str, Override] = {}
    split: dict[str, Override] = {}

    for override in ordered:
        if override.kind is OverrideKind.PIN_LABEL:
            node = override.node_ids[0].value
            existing = pins.get(node)
            if existing is not None and existing.label != override.label:
                conflicts.append(Conflict(existing.id, override.id, f"two different pinned labels on node {node}"))
            pins[node] = override
            if node in blocked:
                conflicts.append(Conflict(blocked[node].id, override.id, f"node {node} is both blocked and pinned"))
        elif override.kind is OverrideKind.BLOCK_NODE:
            node = override.node_ids[0].value
            blocked[node] = override
            if node in pins:
                conflicts.append(Conflict(pins[node].id, override.id, f"node {node} is both pinned and blocked"))
            if node in merged_into:
                conflicts.append(Conflict(merged_into[node].id, override.id, f"node {node} is merged and also blocked"))
        elif override.kind is OverrideKind.FORCE_MERGE:
            for node_id in override.node_ids:
                node = node_id.value
                if node in blocked:
                    conflicts.append(Conflict(blocked[node].id, override.id, f"cannot merge blocked node {node}"))
                if node in split:
                    conflicts.append(Conflict(split[node].id, override.id, f"node {node} is both split and merged"))
                previous = merged_into.get(node)
                if previous is not None and set(previous.node_ids) != set(override.node_ids):
                    conflicts.append(
                        Conflict(previous.id, override.id, f"node {node} is merged into two different groups")
                    )
                merged_into[node] = override
        elif override.kind is OverrideKind.FORCE_SPLIT:
            node = override.node_ids[0].value
            split[node] = override
            if node in merged_into:
                conflicts.append(Conflict(merged_into[node].id, override.id, f"node {node} is both merged and split"))
            if node in blocked:
                conflicts.append(Conflict(blocked[node].id, override.id, f"cannot split blocked node {node}"))
    return tuple(conflicts)


@dataclass(frozen=True, slots=True)
class ReplayResult:
    """The post-override taxonomy plus an audit trail of what actually applied."""

    nodes: tuple[TaxonomyNode, ...]
    applied: tuple[str, ...]
    skipped: tuple[tuple[str, str], ...] = ()
    record_pins: dict[str, str] = field(default_factory=dict)
    blocked_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, object]:
        return {
            "nodes": len(self.nodes),
            "applied": list(self.applied),
            "skipped": [{"id": override_id, "reason": reason} for override_id, reason in self.skipped],
            "record_pins": dict(self.record_pins),
            "blocked_ids": list(self.blocked_ids),
        }


def replay(
    nodes: Sequence[TaxonomyNode],
    overrides: Sequence[Override],
    *,
    strict: bool = True,
) -> ReplayResult:
    """Apply the override log to an induced taxonomy, in order.

    An override targeting a node that no longer exists is *skipped with a
    reason*, not an error: taxonomies evolve, and a two-month-old pin on a
    deprecated theme should not be able to block every future retrain. `strict`
    controls only whether detected conflicts raise or are recorded as skips.
    """
    conflicts = detect_conflicts(overrides)
    if conflicts and strict:
        raise OverrideConflictError(
            "conflicting overrides", details={"conflicts": [conflict.as_dict() for conflict in conflicts]}
        )
    conflicted = {conflict.right for conflict in conflicts}

    current: dict[str, TaxonomyNode] = {node.id.value: node for node in nodes}
    applied: list[str] = []
    skipped: list[tuple[str, str]] = []
    record_pins: dict[str, str] = {}
    blocked: list[str] = []

    for override in sorted(overrides, key=lambda item: item.sort_key):
        if override.id in conflicted:
            skipped.append((override.id, "conflicts with an earlier override"))
            continue
        targets = [node_id.value for node_id in override.node_ids]
        missing = [target for target in targets if target not in current]
        if missing and override.kind is not OverrideKind.RELABEL_RECORD:
            skipped.append((override.id, f"unknown node(s): {', '.join(sorted(missing))}"))
            continue

        if override.kind is OverrideKind.PIN_LABEL:
            node = current[targets[0]]
            current[targets[0]] = node.with_label(override.label).replace(origin=NodeOrigin.MANUAL)
        elif override.kind is OverrideKind.BLOCK_NODE:
            del current[targets[0]]
            blocked.append(targets[0])
            for key, node in list(current.items()):
                if node.parent_id is not None and node.parent_id.value == targets[0]:
                    # Orphaned children are promoted, never deleted: blocking a
                    # parent is a statement about that theme, not its subthemes.
                    current[key] = node.replace(parent_id=None, level=0)
        elif override.kind is OverrideKind.FORCE_MERGE:
            survivors = [current[target] for target in targets]
            primary = max(survivors, key=lambda node: (node.size, node.id.value))
            merged = primary.replace(
                size=sum(node.size for node in survivors),
                centroid=centroid_of([node.centroid for node in survivors]),
                origin=NodeOrigin.MANUAL,
                label=override.label or primary.label,
            )
            for target in targets:
                current.pop(target, None)
            current[merged.id.value] = merged
            for key, node in list(current.items()):
                if node.parent_id is not None and node.parent_id.value in set(targets) - {merged.id.value}:
                    current[key] = node.replace(parent_id=merged.id)
        elif override.kind is OverrideKind.FORCE_SPLIT:
            parent = current[targets[0]]
            share = parent.size // len(override.labels)
            current[parent.id.value] = parent.replace(origin=NodeOrigin.MANUAL)
            for label in override.labels:
                child_id = stable_node_id(label, prefix=parent.id.value[:24], salt="manual-split")
                current[child_id.value] = TaxonomyNode(
                    id=child_id,
                    label=label,
                    description=f"Analyst split of {parent.label}.",
                    centroid=parent.centroid,
                    version_id=parent.version_id,
                    parent_id=parent.id,
                    level=parent.level + 1,
                    size=share,
                    origin=NodeOrigin.MANUAL,
                )
        else:
            if override.record_id is None:  # pragma: no cover - guarded in __post_init__
                skipped.append((override.id, "missing record id"))
                continue
            if targets[0] not in current:
                skipped.append((override.id, f"unknown node(s): {targets[0]}"))
                continue
            record_pins[override.record_id.value] = targets[0]
        applied.append(override.id)

    return ReplayResult(
        nodes=tuple(current.values()),
        applied=tuple(applied),
        skipped=tuple(skipped),
        record_pins=record_pins,
        blocked_ids=tuple(blocked),
    )


def apply_record_pins(assignments: dict[str, str], pins: dict[str, str]) -> dict[str, str]:
    """Overlay per-record analyst decisions on top of classifier output."""
    merged = dict(assignments)
    merged.update(pins)
    return merged
