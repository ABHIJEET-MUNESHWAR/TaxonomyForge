"""The domain model: frozen, slotted, self-validating value objects.

Every type here validates in `__post_init__`, so an invalid `FeedbackRecord` or a
`Vector` of the wrong dimension cannot exist. That is deliberate: the induction
pipeline is a long chain of numeric transforms, and a dimension mismatch six
stages in is far more expensive to diagnose than a rejection at the boundary.

Newtypes (`TenantId`, `RecordId`, `NodeId`, `VersionId`) are separate classes
rather than `str` aliases so the type checker refuses to let a version id be
passed where a node id belongs - the single most likely mix-up in a service whose
whole job is tracking identity across retrains.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum

from .errors import ValidationError

MAX_TEXT_LENGTH = 20_000
MAX_LABEL_LENGTH = 80
MAX_DESCRIPTION_LENGTH = 400
MAX_LEVEL = 3

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


def _now() -> datetime:
    return datetime.now(UTC)


# ------------------------------------------------------------------ newtypes #


@dataclass(frozen=True, slots=True, order=True)
class _Identifier:
    """Shared validation for every id type. Never instantiated directly."""

    value: str

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.value):
            raise ValidationError(
                f"{type(self).__name__} must be 1-128 chars of [A-Za-z0-9._:-] starting alphanumeric",
                details={"value": self.value},
            )

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True, slots=True, order=True)
class TenantId(_Identifier):
    """Identifies one customer's isolated taxonomy universe."""


@dataclass(frozen=True, slots=True, order=True)
class RecordId(_Identifier):
    """Caller-supplied id for a feedback record; the idempotency key on ingest."""


@dataclass(frozen=True, slots=True, order=True)
class NodeId(_Identifier):
    """A taxonomy node. **Stable across retrains** - that is the entire point."""


@dataclass(frozen=True, slots=True, order=True)
class VersionId(_Identifier):
    """One induced taxonomy version."""


# --------------------------------------------------------------------- enums #


class SourceKind(str, Enum):
    SUPPORT_TICKET = "support_ticket"
    CHAT = "chat"
    REVIEW = "review"
    SURVEY = "survey"
    CALL_TRANSCRIPT = "call_transcript"
    SOCIAL = "social"

    @classmethod
    def parse(cls, raw: str) -> SourceKind:
        try:
            return cls(raw.strip().lower())
        except ValueError as exc:
            raise ValidationError(
                f"{raw!r} is not a known source", details={"allowed": [item.value for item in cls]}
            ) from exc


class VersionStatus(str, Enum):
    DRAFT = "draft"
    CANDIDATE = "candidate"
    PROMOTED = "promoted"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"

    @property
    def is_terminal(self) -> bool:
        return self in {VersionStatus.REJECTED, VersionStatus.SUPERSEDED}


class NodeOrigin(str, Enum):
    """How a node came to exist. Drives the stable-id contract in `evolution`."""

    INDUCED = "induced"
    CARRIED = "carried"
    RENAMED = "renamed"
    SPLIT = "split"
    MERGED = "merged"
    MANUAL = "manual"


# The legal status graph. A version may only move along these edges, which is
# what stops a rejected candidate from being promoted by a racing second request.
_TRANSITIONS: dict[VersionStatus, frozenset[VersionStatus]] = {
    VersionStatus.DRAFT: frozenset({VersionStatus.CANDIDATE, VersionStatus.REJECTED}),
    VersionStatus.CANDIDATE: frozenset({VersionStatus.PROMOTED, VersionStatus.REJECTED}),
    VersionStatus.PROMOTED: frozenset({VersionStatus.SUPERSEDED}),
    VersionStatus.REJECTED: frozenset(),
    VersionStatus.SUPERSEDED: frozenset(),
}


def can_transition(current: VersionStatus, target: VersionStatus) -> bool:
    return target in _TRANSITIONS[current]


# -------------------------------------------------------------------- vector #


@dataclass(frozen=True, slots=True)
class Vector:
    """An immutable dense embedding.

    Stored as a tuple rather than a numpy array so it is hashable, comparable and
    safe to keep inside a frozen dataclass. The numeric kernels convert to numpy
    in bulk once per batch, which is where vectorisation actually pays.
    """

    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.values:
            raise ValidationError("a vector must have at least one dimension")
        for component in self.values:
            if not math.isfinite(component):
                raise ValidationError("vector components must be finite")

    @classmethod
    def of(cls, values: Iterable[float]) -> Vector:
        return cls(tuple(float(value) for value in values))

    @classmethod
    def zeros(cls, dim: int) -> Vector:
        if dim < 1:
            raise ValidationError("dim must be >= 1")
        return cls(tuple(0.0 for _ in range(dim)))

    @property
    def dim(self) -> int:
        return len(self.values)

    @property
    def norm(self) -> float:
        return math.sqrt(sum(component * component for component in self.values))

    def normalized(self) -> Vector:
        magnitude = self.norm
        if magnitude == 0.0:
            return self
        return Vector(tuple(component / magnitude for component in self.values))

    def cosine(self, other: Vector) -> float:
        """Cosine similarity, clamped to [-1, 1] against float drift."""
        if self.dim != other.dim:
            raise ValidationError("cosine needs matching dimensions", details={"left": self.dim, "right": other.dim})
        left, right = self.norm, other.norm
        if left == 0.0 or right == 0.0:
            return 0.0
        dot = sum(a * b for a, b in zip(self.values, other.values, strict=True))
        return max(-1.0, min(1.0, dot / (left * right)))

    def distance(self, other: Vector) -> float:
        """Cosine *distance* in [0, 2]. The metric the clusterer minimises."""
        return 1.0 - self.cosine(other)

    def as_list(self) -> list[float]:
        return list(self.values)


def centroid_of(vectors: Sequence[Vector]) -> Vector:
    """Arithmetic mean, re-normalised. Empty input is a caller bug, not a zero."""
    if not vectors:
        raise ValidationError("cannot take the centroid of an empty set")
    dim = vectors[0].dim
    if any(vector.dim != dim for vector in vectors):
        raise ValidationError("all vectors must share a dimension")
    total = [0.0] * dim
    for vector in vectors:
        for index, component in enumerate(vector.values):
            total[index] += component
    count = float(len(vectors))
    return Vector(tuple(component / count for component in total)).normalized()


# ------------------------------------------------------------------- records #


def normalize_text(raw: str) -> str:
    """NFKC-fold and collapse whitespace.

    NFKC matters here: customer feedback arrives with full-width punctuation from
    mobile IMEs and with combining accents from copy-paste, and two records that
    a human would call identical must hash and embed identically.
    """
    folded = unicodedata.normalize("NFKC", raw)
    return " ".join(folded.split())


@dataclass(frozen=True, slots=True)
class FeedbackRecord:
    """One piece of customer feedback from one source."""

    id: RecordId
    tenant_id: TenantId
    source: SourceKind
    text: str
    created_at: datetime
    author_ref: str = ""
    account_ref: str = ""
    language: str = "en"
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        cleaned = normalize_text(self.text)
        if not cleaned:
            raise ValidationError("feedback text must not be empty", details={"record_id": self.id.value})
        if len(cleaned) > MAX_TEXT_LENGTH:
            raise ValidationError(
                "feedback text is too long",
                details={"length": len(cleaned), "limit": MAX_TEXT_LENGTH},
            )
        if len(self.language) > 16:
            raise ValidationError("language tag is too long")
        object.__setattr__(self, "text", cleaned)
        object.__setattr__(self, "language", self.language.strip().lower() or "en")
        if self.created_at.tzinfo is None:
            object.__setattr__(self, "created_at", self.created_at.replace(tzinfo=UTC))

    @property
    def metadata_map(self) -> dict[str, str]:
        return dict(self.metadata)

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id.value,
            "tenant_id": self.tenant_id.value,
            "source": self.source.value,
            "text": self.text,
            "created_at": self.created_at.isoformat(),
            "author_ref": self.author_ref,
            "account_ref": self.account_ref,
            "language": self.language,
            "metadata": self.metadata_map,
        }


@dataclass(frozen=True, slots=True)
class ReasonSpan:
    """A mined *reason*: the substring of a record that carries a complaint or praise.

    Offsets are kept so the UI can highlight the exact phrase, and so the
    grounding verifier can prove a generated label came from real customer words.
    """

    record_id: RecordId
    text: str
    start: int
    end: int
    salience: float = 1.0

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ValidationError("a reason span must have text")
        if self.start < 0 or self.end <= self.start:
            raise ValidationError(
                "span offsets must satisfy 0 <= start < end", details={"start": self.start, "end": self.end}
            )
        if not math.isfinite(self.salience) or self.salience < 0.0:
            raise ValidationError("salience must be a finite, non-negative number")

    @property
    def length(self) -> int:
        return self.end - self.start

    def as_dict(self) -> dict[str, object]:
        return {
            "record_id": self.record_id.value,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "salience": round(self.salience, 6),
        }


# ------------------------------------------------------------------ taxonomy #


@dataclass(frozen=True, slots=True)
class TaxonomyNode:
    """One label in the induced taxonomy."""

    id: NodeId
    label: str
    centroid: Vector
    version_id: VersionId
    description: str = ""
    parent_id: NodeId | None = None
    level: int = 0
    size: int = 0
    origin: NodeOrigin = NodeOrigin.INDUCED

    def __post_init__(self) -> None:
        label = normalize_text(self.label)
        if not label:
            raise ValidationError("a taxonomy node must have a label", details={"node_id": self.id.value})
        if len(label) > MAX_LABEL_LENGTH:
            raise ValidationError("label is too long", details={"length": len(label), "limit": MAX_LABEL_LENGTH})
        description = normalize_text(self.description)
        if len(description) > MAX_DESCRIPTION_LENGTH:
            raise ValidationError(
                "description is too long", details={"length": len(description), "limit": MAX_DESCRIPTION_LENGTH}
            )
        if not 0 <= self.level < MAX_LEVEL:
            raise ValidationError("level must be in [0, 3)", details={"level": self.level})
        if self.level == 0 and self.parent_id is not None:
            raise ValidationError("a root node cannot have a parent", details={"node_id": self.id.value})
        if self.level > 0 and self.parent_id is None:
            raise ValidationError("a non-root node must have a parent", details={"node_id": self.id.value})
        if self.parent_id is not None and self.parent_id == self.id:
            raise ValidationError("a node cannot be its own parent", details={"node_id": self.id.value})
        if self.size < 0:
            raise ValidationError("size must be >= 0")
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "description", description)

    @property
    def is_root(self) -> bool:
        return self.parent_id is None

    def with_label(self, label: str, description: str = "") -> TaxonomyNode:
        return self.replace(label=label, description=description or self.description)

    def replace(self, **changes: object) -> TaxonomyNode:
        """Structural copy-with. Frozen types need one place that knows the fields."""
        current: dict[str, object] = {
            "id": self.id,
            "label": self.label,
            "centroid": self.centroid,
            "version_id": self.version_id,
            "description": self.description,
            "parent_id": self.parent_id,
            "level": self.level,
            "size": self.size,
            "origin": self.origin,
        }
        current.update(changes)
        return TaxonomyNode(**current)  # type: ignore[arg-type]

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id.value,
            "label": self.label,
            "description": self.description,
            "parent_id": self.parent_id.value if self.parent_id else None,
            "level": self.level,
            "size": self.size,
            "version_id": self.version_id.value,
            "origin": self.origin.value,
        }

    def as_row(self) -> dict[str, object]:
        """The persistence view: `as_dict` plus the centroid.

        The centroid is deliberately absent from `as_dict` - it is a few hundred
        floats that no API client asked for and that would drown every log line
        it appeared in. But it *is* the node's identity for cross-version
        matching, so anything durable has to keep it: a taxonomy reloaded without
        centroids cannot classify and cannot retain a single id on the next
        retrain.
        """
        return {**self.as_dict(), "centroid": list(self.centroid.values)}


@dataclass(frozen=True, slots=True)
class TaxonomyVersion:
    """An immutable taxonomy snapshot with a lifecycle status."""

    id: VersionId
    tenant_id: TenantId
    nodes: tuple[TaxonomyNode, ...]
    created_at: datetime = field(default_factory=_now)
    parent_version_id: VersionId | None = None
    status: VersionStatus = VersionStatus.DRAFT

    def __post_init__(self) -> None:
        seen: set[str] = set()
        for node in self.nodes:
            if node.id.value in seen:
                raise ValidationError("duplicate node id in a version", details={"node_id": node.id.value})
            seen.add(node.id.value)
        for node in self.nodes:
            if node.parent_id is not None and node.parent_id.value not in seen:
                raise ValidationError(
                    "parent_id points outside the version",
                    details={"node_id": node.id.value, "parent_id": node.parent_id.value},
                )
        if self.parent_version_id is not None and self.parent_version_id == self.id:
            raise ValidationError("a version cannot be its own parent")
        if self.created_at.tzinfo is None:
            object.__setattr__(self, "created_at", self.created_at.replace(tzinfo=UTC))

    @property
    def size(self) -> int:
        return len(self.nodes)

    @property
    def depth(self) -> int:
        return 1 + max((node.level for node in self.nodes), default=-1)

    @property
    def roots(self) -> tuple[TaxonomyNode, ...]:
        return tuple(node for node in self.nodes if node.is_root)

    def node(self, node_id: NodeId) -> TaxonomyNode | None:
        for candidate in self.nodes:
            if candidate.id == node_id:
                return candidate
        return None

    def children_of(self, node_id: NodeId) -> tuple[TaxonomyNode, ...]:
        return tuple(node for node in self.nodes if node.parent_id == node_id)

    def with_status(self, status: VersionStatus) -> TaxonomyVersion:
        if status is not self.status and not can_transition(self.status, status):
            raise ValidationError(
                f"cannot move a version from {self.status.value} to {status.value}",
                details={"version_id": self.id.value},
            )
        return TaxonomyVersion(
            id=self.id,
            tenant_id=self.tenant_id,
            nodes=self.nodes,
            created_at=self.created_at,
            parent_version_id=self.parent_version_id,
            status=status,
        )

    def with_nodes(self, nodes: Sequence[TaxonomyNode]) -> TaxonomyVersion:
        return TaxonomyVersion(
            id=self.id,
            tenant_id=self.tenant_id,
            nodes=tuple(nodes),
            created_at=self.created_at,
            parent_version_id=self.parent_version_id,
            status=self.status,
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id.value,
            "tenant_id": self.tenant_id.value,
            "created_at": self.created_at.isoformat(),
            "parent_version_id": self.parent_version_id.value if self.parent_version_id else None,
            "status": self.status.value,
            "size": self.size,
            "depth": self.depth,
            "nodes": [node.as_dict() for node in self.nodes],
        }


@dataclass(frozen=True, slots=True)
class Assignment:
    """One record's placement in the taxonomy, with the confidence behind it."""

    record_id: RecordId
    node_id: NodeId | None
    raw_score: float
    confidence: float
    abstained: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.raw_score):
            raise ValidationError("raw_score must be finite")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValidationError("confidence must be in [0, 1]", details={"confidence": self.confidence})
        if self.abstained and self.node_id is not None:
            raise ValidationError("an abstained assignment must not name a node")
        if not self.abstained and self.node_id is None:
            raise ValidationError("a non-abstained assignment must name a node")

    def as_dict(self) -> dict[str, object]:
        return {
            "record_id": self.record_id.value,
            "node_id": self.node_id.value if self.node_id else None,
            "raw_score": round(self.raw_score, 6),
            "confidence": round(self.confidence, 6),
            "abstained": self.abstained,
        }
