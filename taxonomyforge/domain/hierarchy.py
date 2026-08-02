"""Turning flat clusters into a 2-3 level hierarchy.

A flat list of 24 themes is not a taxonomy - it is a tag cloud. Analysts navigate
by drilling in, so the induced structure has to have parents. The construction is
bottom-up agglomerative merging of the *leaf centroids*: repeatedly join the two
closest groups while their similarity clears a threshold, then materialise each
surviving group as a parent whose centroid is the mean of its children.

Why agglomerative rather than a second k-means at the parent level: k-means at
level 0 would need its own k, which reintroduces the exact question the leaf
sweep just answered, and it would place parents that no leaf actually sits near.
Merging by similarity is parameterised by one number an analyst can reason about
("how similar do two themes have to be to share a parent").

Slugs are derived deterministically from the label so the same theme text yields
the same id on every machine - the first half of the stable-id guarantee. The
second half is `evolution`, which carries ids across *different* label text.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .embedding import cosine_matrix, l2_normalize
from .errors import ValidationError
from .model import NodeId, NodeOrigin, TaxonomyNode, Vector, VersionId

DEFAULT_MERGE_THRESHOLD = 0.62
DEFAULT_MAX_CHILDREN = 8
MAX_SLUG_LENGTH = 48

_SLUG_STRIP_RE = re.compile(r"[^a-z0-9]+")


def slugify(label: str) -> str:
    """ASCII-fold, lowercase, hyphenate. Empty input is a caller bug."""
    folded = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_STRIP_RE.sub("-", folded.lower()).strip("-")
    return slug[:MAX_SLUG_LENGTH].strip("-")


def stable_node_id(label: str, *, prefix: str = "", salt: str = "") -> NodeId:
    """A deterministic id for a label.

    The 6-hex suffix is a digest of the *full* label, so two labels that share a
    truncated slug ("export-fails-on-large..." twice) still get distinct ids,
    and a label that is pure punctuation or non-Latin still gets a valid id.
    """
    slug = slugify(label)
    digest = hashlib.blake2b(f"{salt}|{label}".encode(), digest_size=3).hexdigest()
    head = f"{prefix}-{slug}" if prefix and slug else (prefix or slug)
    return NodeId(f"{head}-{digest}" if head else f"n-{digest}")


@dataclass(frozen=True, slots=True)
class Group:
    """A set of leaf clusters that will become one parent."""

    members: tuple[int, ...]
    centroid: np.ndarray = field(compare=False)

    @property
    def size(self) -> int:
        return len(self.members)


def agglomerate(
    centroids: np.ndarray,
    *,
    threshold: float = DEFAULT_MERGE_THRESHOLD,
    max_children: int = DEFAULT_MAX_CHILDREN,
) -> tuple[Group, ...]:
    """Greedy average-linkage merging on cosine similarity.

    Deterministic: at equal similarity the lowest index pair wins, so the result
    does not depend on dict or set iteration order. Complexity O(k³) worst case
    for k leaf clusters, which is irrelevant at the k this service produces
    (bounded by the k-sweep ceiling, typically <= 32).
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValidationError("threshold must be in [0, 1]", details={"threshold": threshold})
    if max_children < 1:
        raise ValidationError("max_children must be >= 1")
    matrix = np.atleast_2d(np.asarray(centroids, dtype=np.float64))
    count = matrix.shape[0]
    if count == 0:
        return ()

    groups: list[Group] = [Group(members=(index,), centroid=matrix[index].copy()) for index in range(count)]
    while len(groups) > 1:
        stacked = l2_normalize(np.asarray([group.centroid for group in groups], dtype=np.float64))
        similarity = cosine_matrix(stacked, stacked)
        np.fill_diagonal(similarity, -np.inf)
        # Merging would breach the fan-out cap for this pair: mask it out.
        for i, left in enumerate(groups):
            for j, right in enumerate(groups):
                if i != j and left.size + right.size > max_children:
                    similarity[i, j] = -np.inf
        best = float(similarity.max())
        if best < threshold or not np.isfinite(best):
            break
        flat = int(np.argmax(similarity))
        i, j = divmod(flat, len(groups))
        if i > j:
            i, j = j, i
        merged_members = tuple(sorted(groups[i].members + groups[j].members))
        merged_centroid = matrix[list(merged_members)].mean(axis=0)
        groups = [group for index, group in enumerate(groups) if index not in {i, j}]
        groups.append(Group(members=merged_members, centroid=merged_centroid))
        groups.sort(key=lambda group: group.members[0])
    return tuple(groups)


@dataclass(frozen=True, slots=True)
class LeafSpec:
    """What the caller knows about one leaf cluster before it becomes a node."""

    label: str
    description: str
    centroid: Vector
    size: int

    def __post_init__(self) -> None:
        if self.size < 0:
            raise ValidationError("size must be >= 0")


@dataclass(frozen=True, slots=True)
class Hierarchy:
    """The built tree plus the leaf-index -> node-id map the classifier needs."""

    nodes: tuple[TaxonomyNode, ...]
    leaf_ids: tuple[NodeId, ...]
    parent_ids: tuple[NodeId, ...]

    @property
    def depth(self) -> int:
        return 1 + max((node.level for node in self.nodes), default=-1)

    def as_dict(self) -> dict[str, object]:
        return {
            "nodes": len(self.nodes),
            "leaves": len(self.leaf_ids),
            "parents": len(self.parent_ids),
            "depth": self.depth,
        }


def parent_label(children: Sequence[LeafSpec]) -> str:
    """Name a parent from the words its children share.

    Shared vocabulary first (that is genuinely what the group is about); the
    largest child's label as a fallback, because an invented parent name would be
    exactly the kind of ungrounded text the verifier exists to reject.
    """
    if not children:
        raise ValidationError("a parent needs at least one child")
    if len(children) == 1:
        return children[0].label
    token_sets = [set(child.label.lower().split()) for child in children]
    shared = set.intersection(*token_sets) if token_sets else set()
    if shared:
        ordered = [token for token in children[0].label.lower().split() if token in shared]
        candidate = " ".join(ordered).strip()
        if candidate:
            return candidate
    return max(children, key=lambda child: (child.size, child.label)).label


def build_hierarchy(
    leaves: Sequence[LeafSpec],
    version_id: VersionId,
    *,
    threshold: float = DEFAULT_MERGE_THRESHOLD,
    max_children: int = DEFAULT_MAX_CHILDREN,
    salt: str = "",
) -> Hierarchy:
    """Materialise leaves and their induced parents as `TaxonomyNode`s.

    A group of exactly one leaf becomes a root leaf rather than a parent with a
    single child: a one-child branch adds a click and no information.
    """
    if not leaves:
        return Hierarchy(nodes=(), leaf_ids=(), parent_ids=())

    centroids = np.asarray([leaf.centroid.values for leaf in leaves], dtype=np.float64)
    groups = agglomerate(centroids, threshold=threshold, max_children=max_children)

    nodes: list[TaxonomyNode] = []
    leaf_ids: list[NodeId | None] = [None] * len(leaves)
    parent_ids: list[NodeId] = []

    for group in groups:
        members = [leaves[index] for index in group.members]
        if len(members) == 1:
            index = group.members[0]
            leaf = members[0]
            node_id = stable_node_id(leaf.label, salt=salt)
            nodes.append(
                TaxonomyNode(
                    id=node_id,
                    label=leaf.label,
                    description=leaf.description,
                    centroid=leaf.centroid,
                    version_id=version_id,
                    parent_id=None,
                    level=0,
                    size=leaf.size,
                    origin=NodeOrigin.INDUCED,
                )
            )
            leaf_ids[index] = node_id
            continue

        label = parent_label(members)
        parent_id = stable_node_id(label, prefix="grp", salt=salt)
        parent_centroid = Vector.of(centroids[list(group.members)].mean(axis=0).tolist()).normalized()
        nodes.append(
            TaxonomyNode(
                id=parent_id,
                label=label,
                description=f"Groups {len(members)} related themes.",
                centroid=parent_centroid,
                version_id=version_id,
                parent_id=None,
                level=0,
                size=sum(child.size for child in members),
                origin=NodeOrigin.INDUCED,
            )
        )
        parent_ids.append(parent_id)
        for index in group.members:
            leaf = leaves[index]
            child_id = stable_node_id(leaf.label, salt=salt)
            nodes.append(
                TaxonomyNode(
                    id=child_id,
                    label=leaf.label,
                    description=leaf.description,
                    centroid=leaf.centroid,
                    version_id=version_id,
                    parent_id=parent_id,
                    level=1,
                    size=leaf.size,
                    origin=NodeOrigin.INDUCED,
                )
            )
            leaf_ids[index] = child_id

    resolved = tuple(node_id for node_id in leaf_ids if node_id is not None)
    if len(resolved) != len(leaves):  # pragma: no cover - every leaf is in exactly one group
        raise ValidationError("hierarchy construction dropped a leaf")
    return Hierarchy(nodes=_dedupe(nodes), leaf_ids=resolved, parent_ids=tuple(parent_ids))


def _dedupe(nodes: Sequence[TaxonomyNode]) -> tuple[TaxonomyNode, ...]:
    """Two identical labels hash to one id; keep the first and sum the sizes.

    Without this a corpus with two clusters the labeller named identically would
    fail `TaxonomyVersion`'s duplicate-id invariant at the very end of the saga.
    """
    seen: dict[str, TaxonomyNode] = {}
    for node in nodes:
        existing = seen.get(node.id.value)
        seen[node.id.value] = node if existing is None else existing.replace(size=existing.size + node.size)
    return tuple(seen.values())
