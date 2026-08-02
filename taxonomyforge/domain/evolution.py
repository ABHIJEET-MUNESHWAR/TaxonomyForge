"""Taxonomy evolution: the part that makes retraining safe.

The problem this module exists for
----------------------------------
Induce a taxonomy on Monday, get `billing-double-charge`. Ingest a week of
feedback, re-induce on Friday, and a naive pipeline hands back
`duplicate-billing-charges` with a brand-new id. Every dashboard filter, every
saved view, every alert rule and every downstream join that referenced Monday's
id is now silently empty. The taxonomy did not change; only its identifiers did.
That is the single most destructive failure mode in this product, and it is
invisible - nothing errors, the numbers just go to zero.

So re-induction is never allowed to mint ids freely. It produces a *proposal*:

    MATCH      one old node, one new node, same label      -> id carried over
    RENAME     one old node, one new node, new label       -> id carried over
    SPLIT      one old node, several new nodes             -> primary carries the id
    MERGE      several old nodes, one new node             -> largest carries the id
    NEW        a new node with no old counterpart          -> a fresh id, honestly
    DEPRECATE  an old node with no new counterpart         -> retired, never reused

Matching is greedy maximum-similarity on centroids. Greedy rather than optimal
(Hungarian) on purpose: it is O(n·m log(n·m)) instead of O(n³), it is trivially
explainable to an analyst reviewing a diff ("these two were the most similar pair
left"), and on the near-diagonal similarity matrices this domain produces the two
agree almost always. When they disagree, the difference is one borderline pair
that a human is reviewing anyway.

Stability is then *measured*, not asserted: id retention, label churn, Adjusted
Rand Index between the two assignment partitions, and per-node centroid drift.
Those four numbers are what the quality gate and the Grafana dashboard consume.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .embedding import cosine_matrix
from .errors import ValidationError
from .hierarchy import stable_node_id
from .model import NodeId, NodeOrigin, TaxonomyNode, TaxonomyVersion, VersionId

DEFAULT_MATCH_THRESHOLD = 0.55
DEFAULT_SPLIT_THRESHOLD = 0.45
DEFAULT_MERGE_THRESHOLD = 0.45


class ProposalKind(str, Enum):
    MATCH = "match"
    RENAME = "rename"
    SPLIT = "split"
    MERGE = "merge"
    NEW = "new"
    DEPRECATE = "deprecate"

    @property
    def preserves_id(self) -> bool:
        """Whether this transition carries at least one id forward."""
        return self in {ProposalKind.MATCH, ProposalKind.RENAME, ProposalKind.SPLIT, ProposalKind.MERGE}


@dataclass(frozen=True, slots=True)
class EvolutionProposal:
    """One proposed transition between the promoted and the candidate taxonomy."""

    kind: ProposalKind
    old_ids: tuple[NodeId, ...] = ()
    new_index: int | None = None
    extra_indices: tuple[int, ...] = ()
    assigned_id: NodeId | None = None
    old_label: str = ""
    new_label: str = ""
    similarity: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.similarity):
            raise ValidationError("similarity must be finite")
        if self.kind is ProposalKind.DEPRECATE:
            if not self.old_ids or self.new_index is not None:
                raise ValidationError("a deprecate proposal names old ids and no new node")
        elif self.kind is ProposalKind.NEW:
            if self.old_ids or self.new_index is None:
                raise ValidationError("a new proposal names a new node and no old ids")
        elif self.new_index is None or not self.old_ids:
            raise ValidationError(f"a {self.kind.value} proposal needs both sides")

    @property
    def label_changed(self) -> bool:
        return self.kind is ProposalKind.RENAME

    def as_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "old_ids": [node_id.value for node_id in self.old_ids],
            "assigned_id": self.assigned_id.value if self.assigned_id else None,
            "old_label": self.old_label,
            "new_label": self.new_label,
            "similarity": round(self.similarity, 6),
            "new_index": self.new_index,
            "extra_indices": list(self.extra_indices),
        }


@dataclass(frozen=True, slots=True)
class StabilityReport:
    """The four numbers that decide whether a retrain is safe to promote."""

    previous_nodes: int
    candidate_nodes: int
    retained_ids: int
    renamed_ids: int
    new_ids: int
    deprecated_ids: int
    splits: int
    merges: int
    adjusted_rand_index: float
    mean_centroid_drift: float
    max_centroid_drift: float

    @property
    def id_retention(self) -> float:
        """Share of previous ids still present. 1.0 means nothing broke."""
        return self.retained_ids / self.previous_nodes if self.previous_nodes else 1.0

    @property
    def label_churn(self) -> float:
        """Share of *retained* ids whose label text changed."""
        return self.renamed_ids / self.retained_ids if self.retained_ids else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "previous_nodes": self.previous_nodes,
            "candidate_nodes": self.candidate_nodes,
            "retained_ids": self.retained_ids,
            "renamed_ids": self.renamed_ids,
            "new_ids": self.new_ids,
            "deprecated_ids": self.deprecated_ids,
            "splits": self.splits,
            "merges": self.merges,
            "id_retention": round(self.id_retention, 6),
            "label_churn": round(self.label_churn, 6),
            "adjusted_rand_index": round(self.adjusted_rand_index, 6),
            "mean_centroid_drift": round(self.mean_centroid_drift, 6),
            "max_centroid_drift": round(self.max_centroid_drift, 6),
        }


@dataclass(frozen=True, slots=True)
class EvolutionPlan:
    """The proposals plus the nodes they produce."""

    proposals: tuple[EvolutionProposal, ...]
    nodes: tuple[TaxonomyNode, ...]
    stability: StabilityReport
    drifts: tuple[tuple[str, float], ...] = field(default=())

    def of_kind(self, kind: ProposalKind) -> tuple[EvolutionProposal, ...]:
        return tuple(proposal for proposal in self.proposals if proposal.kind is kind)

    def counts(self) -> dict[str, int]:
        return {kind.value: len(self.of_kind(kind)) for kind in ProposalKind}

    def as_dict(self) -> dict[str, object]:
        return {
            "counts": self.counts(),
            "proposals": [proposal.as_dict() for proposal in self.proposals],
            "stability": self.stability.as_dict(),
            "drifts": [{"node_id": node_id, "drift": round(value, 6)} for node_id, value in self.drifts],
        }


# ------------------------------------------------------------------ matching #


def _similarity(previous: Sequence[TaxonomyNode], candidate: Sequence[TaxonomyNode]) -> np.ndarray:
    if not previous or not candidate:
        return np.zeros((len(previous), len(candidate)), dtype=np.float64)
    left = np.asarray([node.centroid.values for node in previous], dtype=np.float64)
    right = np.asarray([node.centroid.values for node in candidate], dtype=np.float64)
    if left.shape[1] != right.shape[1]:
        raise ValidationError(
            "cannot diff taxonomies embedded at different dimensions",
            details={"previous_dim": int(left.shape[1]), "candidate_dim": int(right.shape[1])},
        )
    return cosine_matrix(left, right)


def greedy_match(similarity: np.ndarray, threshold: float) -> list[tuple[int, int, float]]:
    """One-to-one greedy assignment above `threshold`, highest similarity first.

    Ties are broken by (old index, new index) so the result is independent of
    numpy's sort stability and identical across runs.
    """
    if similarity.size == 0:
        return []
    rows, columns = similarity.shape
    pairs = sorted(
        (
            (float(similarity[row, column]), row, column)
            for row in range(rows)
            for column in range(columns)
            if float(similarity[row, column]) >= threshold
        ),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    used_rows: set[int] = set()
    used_columns: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    for score, row, column in pairs:
        if row in used_rows or column in used_columns:
            continue
        used_rows.add(row)
        used_columns.add(column)
        matched.append((row, column, score))
    return matched


def _split_id(base: NodeId, label: str) -> NodeId:
    """A child id that visibly descends from the node it split out of."""
    return stable_node_id(label, prefix=base.value[:24], salt="split")


# ------------------------------------------------------------------ metrics #


def adjusted_rand_index(left: Mapping[str, str], right: Mapping[str, str]) -> float:
    """ARI over the records both partitions label.

    Raw agreement is worthless here: two random partitions of the same corpus
    agree on a large share of pairs purely by chance, and that chance share grows
    with the number of clusters. ARI subtracts the expected agreement, so 0.0 is
    "no better than chance" and 1.0 is identical. Complexity O(n + a·b) for a and
    b distinct labels.
    """
    shared = sorted(set(left) & set(right))
    n = len(shared)
    if n < 2:
        return 1.0 if n == 1 else 0.0

    left_labels = sorted({left[key] for key in shared})
    right_labels = sorted({right[key] for key in shared})
    left_index = {label: position for position, label in enumerate(left_labels)}
    right_index = {label: position for position, label in enumerate(right_labels)}

    table = np.zeros((len(left_labels), len(right_labels)), dtype=np.int64)
    for key in shared:
        table[left_index[left[key]], right_index[right[key]]] += 1

    def choose2(values: np.ndarray) -> float:
        return float((values * (values - 1) / 2).sum())

    index = choose2(table)
    a_sum = choose2(table.sum(axis=1))
    b_sum = choose2(table.sum(axis=0))
    total = n * (n - 1) / 2
    expected = (a_sum * b_sum) / total if total else 0.0
    maximum = (a_sum + b_sum) / 2
    denominator = maximum - expected
    if denominator == 0.0:
        # Both partitions are trivial (one cluster each, or all singletons):
        # they agree perfectly and ARI is undefined, so report perfect agreement.
        return 1.0
    return float((index - expected) / denominator)


def centroid_drift(previous: TaxonomyNode, candidate: TaxonomyNode) -> float:
    """Cosine distance a retained node's meaning moved. 0 = identical."""
    return max(0.0, previous.centroid.distance(candidate.centroid))


# --------------------------------------------------------------------- diff #


def diff_versions(
    previous: TaxonomyVersion | None,
    candidate_nodes: Sequence[TaxonomyNode],
    version_id: VersionId,
    *,
    match_threshold: float = DEFAULT_MATCH_THRESHOLD,
    split_threshold: float = DEFAULT_SPLIT_THRESHOLD,
    merge_threshold: float = DEFAULT_MERGE_THRESHOLD,
    previous_assignments: Mapping[str, str] | None = None,
    candidate_assignments: Mapping[str, str] | None = None,
) -> EvolutionPlan:
    """Diff a promoted version against freshly induced nodes, preserving ids.

    The output nodes are the candidate nodes rewritten with carried-over ids and
    an `origin` that records how each one came to be. Parent links are rewritten
    with the same map, so a child whose parent was renamed still points at the
    parent's stable id rather than at a dangling one.
    """
    if not 0.0 <= match_threshold <= 1.0:
        raise ValidationError("match_threshold must be in [0, 1]")
    if split_threshold > match_threshold or merge_threshold > match_threshold:
        raise ValidationError("split/merge thresholds must not exceed the match threshold")

    candidates = tuple(candidate_nodes)
    if previous is None or not previous.nodes:
        proposals = tuple(
            EvolutionProposal(kind=ProposalKind.NEW, new_index=index, assigned_id=node.id, new_label=node.label)
            for index, node in enumerate(candidates)
        )
        nodes = tuple(node.replace(version_id=version_id, origin=NodeOrigin.INDUCED) for node in candidates)
        stability = StabilityReport(
            previous_nodes=0,
            candidate_nodes=len(candidates),
            retained_ids=0,
            renamed_ids=0,
            new_ids=len(candidates),
            deprecated_ids=0,
            splits=0,
            merges=0,
            adjusted_rand_index=0.0,
            mean_centroid_drift=0.0,
            max_centroid_drift=0.0,
        )
        return EvolutionPlan(proposals=proposals, nodes=nodes, stability=stability)

    old_nodes = tuple(previous.nodes)
    similarity = _similarity(old_nodes, candidates)
    matched = greedy_match(similarity, match_threshold)

    matched_old = {row for row, _column, _score in matched}
    matched_new = {column for _row, column, _score in matched}

    proposals: list[EvolutionProposal] = []
    # candidate index -> (id it will carry, origin, the old ids it absorbed)
    resolution: dict[int, tuple[NodeId, NodeOrigin, tuple[NodeId, ...]]] = {}
    drifts: list[tuple[str, float]] = []
    renamed = 0

    for row, column, score in matched:
        old, new = old_nodes[row], candidates[column]
        kind = ProposalKind.MATCH if old.label == new.label else ProposalKind.RENAME
        if kind is ProposalKind.RENAME:
            renamed += 1
        origin = NodeOrigin.CARRIED if kind is ProposalKind.MATCH else NodeOrigin.RENAMED
        resolution[column] = (old.id, origin, (old.id,))
        drifts.append((old.id.value, centroid_drift(old, new)))
        proposals.append(
            EvolutionProposal(
                kind=kind,
                old_ids=(old.id,),
                new_index=column,
                assigned_id=old.id,
                old_label=old.label,
                new_label=new.label,
                similarity=score,
            )
        )

    # SPLIT: an unmatched candidate that is still close to an already-matched old
    # node is a piece that broke off it, not an unrelated new theme.
    split_children: dict[int, list[int]] = {}
    for column in range(len(candidates)):
        if column in matched_new:
            continue
        best_row, best_score = -1, split_threshold
        for row in matched_old:
            score = float(similarity[row, column])
            if score >= best_score:
                best_row, best_score = row, score
        if best_row < 0:
            continue
        parent_old = old_nodes[best_row]
        child = candidates[column]
        assigned = _split_id(parent_old.id, child.label)
        resolution[column] = (assigned, NodeOrigin.SPLIT, (parent_old.id,))
        split_children.setdefault(best_row, []).append(column)
        matched_new.add(column)
        proposals.append(
            EvolutionProposal(
                kind=ProposalKind.SPLIT,
                old_ids=(parent_old.id,),
                new_index=column,
                assigned_id=assigned,
                old_label=parent_old.label,
                new_label=child.label,
                similarity=best_score,
            )
        )

    # MERGE: an unmatched old node that is close to a candidate someone else
    # already claimed has been absorbed into it.
    merges: dict[int, list[int]] = {}
    for row in range(len(old_nodes)):
        if row in matched_old:
            continue
        best_column, best_score = -1, merge_threshold
        for column in matched_new:
            score = float(similarity[row, column])
            if score >= best_score:
                best_column, best_score = column, score
        if best_column < 0:
            continue
        merges.setdefault(best_column, []).append(row)
        matched_old.add(row)

    for column, rows in sorted(merges.items()):
        absorbed = tuple(old_nodes[row].id for row in sorted(rows))
        carried, _origin, existing = resolution[column]
        resolution[column] = (carried, NodeOrigin.MERGED, existing + absorbed)
        proposals.append(
            EvolutionProposal(
                kind=ProposalKind.MERGE,
                old_ids=existing + absorbed,
                new_index=column,
                assigned_id=carried,
                old_label=" + ".join(old_nodes[row].label for row in sorted(rows)),
                new_label=candidates[column].label,
                similarity=float(max(similarity[row, column] for row in rows)),
            )
        )

    for column, node in enumerate(candidates):
        if column in resolution:
            continue
        resolution[column] = (node.id, NodeOrigin.INDUCED, ())
        proposals.append(
            EvolutionProposal(kind=ProposalKind.NEW, new_index=column, assigned_id=node.id, new_label=node.label)
        )

    deprecated = tuple(old_nodes[row] for row in range(len(old_nodes)) if row not in matched_old)
    for node in deprecated:
        proposals.append(EvolutionProposal(kind=ProposalKind.DEPRECATE, old_ids=(node.id,), old_label=node.label))

    id_map = {candidates[column].id.value: assigned for column, (assigned, _origin, _old) in resolution.items()}
    rewritten: list[TaxonomyNode] = []
    for column, node in enumerate(candidates):
        assigned, origin, _absorbed = resolution[column]
        parent = node.parent_id
        rewritten.append(
            node.replace(
                id=assigned,
                version_id=version_id,
                origin=origin,
                parent_id=id_map.get(parent.value, parent) if parent else None,
            )
        )

    retained = sum(1 for _column, (_id, origin, _old) in resolution.items() if origin is not NodeOrigin.INDUCED)
    ari = (
        adjusted_rand_index(previous_assignments, candidate_assignments)
        if previous_assignments and candidate_assignments
        else 0.0
    )
    drift_values = [value for _node_id, value in drifts]
    stability = StabilityReport(
        previous_nodes=len(old_nodes),
        candidate_nodes=len(candidates),
        retained_ids=retained,
        renamed_ids=renamed,
        new_ids=sum(1 for proposal in proposals if proposal.kind is ProposalKind.NEW),
        deprecated_ids=len(deprecated),
        splits=sum(len(children) for children in split_children.values()),
        merges=sum(len(rows) for rows in merges.values()),
        adjusted_rand_index=ari,
        mean_centroid_drift=float(np.mean(drift_values)) if drift_values else 0.0,
        max_centroid_drift=float(max(drift_values)) if drift_values else 0.0,
    )
    ordered = sorted(proposals, key=lambda proposal: (proposal.kind.value, proposal.new_label, proposal.old_label))
    return EvolutionPlan(
        proposals=tuple(ordered),
        nodes=tuple(rewritten),
        stability=stability,
        drifts=tuple(sorted(drifts)),
    )
