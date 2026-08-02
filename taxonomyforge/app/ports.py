"""Ports: what the application layer needs, expressed as protocols.

These are the *only* thing the use cases depend on. Every one is a
`@runtime_checkable Protocol` rather than an ABC, so an adapter satisfies a port
by having the right shape - no inheritance, no registration, no import from
`adapters` back into `app`. Dependencies point inward, always.

The practical payoff is that `tests/app/` runs the entire induction saga against
in-memory doubles at full speed, and `container.py` is the only file in the
codebase that knows Postgres or Kafka exist.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Protocol, runtime_checkable

from ..domain.model import (
    Assignment,
    FeedbackRecord,
    NodeId,
    RecordId,
    TaxonomyVersion,
    TenantId,
    Vector,
    VersionId,
    VersionStatus,
)
from ..domain.overrides import Override


@runtime_checkable
class Clock(Protocol):
    """Time as a dependency. Untestable code is usually code that called now()."""

    def now(self) -> datetime: ...


class SystemClock:
    """The real clock. The only implementation that touches the OS."""

    __slots__ = ()

    def now(self) -> datetime:
        from datetime import UTC  # noqa: PLC0415

        return datetime.now(UTC)


class FixedClock:
    """A clock that only moves when a test tells it to."""

    __slots__ = ("_now",)

    def __init__(self, now: datetime) -> None:
        self._now = now

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        from datetime import timedelta  # noqa: PLC0415

        self._now = self._now + timedelta(seconds=seconds)


@runtime_checkable
class FeedbackRepository(Protocol):
    """Durable storage for raw feedback, sharded by tenant."""

    async def add(self, records: Sequence[FeedbackRecord]) -> int: ...

    async def list_for_tenant(
        self, tenant_id: TenantId, *, since: datetime | None = None, limit: int = 10_000
    ) -> tuple[FeedbackRecord, ...]: ...

    async def get(self, tenant_id: TenantId, record_id: RecordId) -> FeedbackRecord | None: ...

    async def count(self, tenant_id: TenantId) -> int: ...


@runtime_checkable
class TaxonomyStore(Protocol):
    """Versioned taxonomies. At most one promoted version per tenant, ever."""

    async def save(self, version: TaxonomyVersion) -> None: ...

    async def get(self, tenant_id: TenantId, version_id: VersionId) -> TaxonomyVersion | None: ...

    async def promoted(self, tenant_id: TenantId) -> TaxonomyVersion | None: ...

    async def list_versions(self, tenant_id: TenantId, *, limit: int = 50) -> tuple[TaxonomyVersion, ...]: ...

    async def set_status(self, tenant_id: TenantId, version_id: VersionId, status: VersionStatus) -> None: ...


@runtime_checkable
class AssignmentReadModel(Protocol):
    """The query side of CQRS: denormalised, rebuilt on promotion."""

    async def replace(self, tenant_id: TenantId, version_id: VersionId, assignments: Sequence[Assignment]) -> None: ...

    async def for_record(self, tenant_id: TenantId, record_id: RecordId) -> tuple[Assignment, ...]: ...

    async def top_nodes(self, tenant_id: TenantId, *, limit: int = 10) -> tuple[tuple[NodeId, int], ...]: ...

    async def trend(self, tenant_id: TenantId, node_id: NodeId, *, buckets: int = 6) -> tuple[tuple[int, int], ...]: ...


@runtime_checkable
class OverrideStore(Protocol):
    """The analyst decision log. Append-only by design."""

    async def append(self, override: Override) -> None: ...

    async def list_for_tenant(self, tenant_id: TenantId) -> tuple[Override, ...]: ...


@runtime_checkable
class GoldenSetStore(Protocol):
    """Human-verified `record -> node` labels used to score a candidate."""

    async def register(self, tenant_id: TenantId, labels: Mapping[str, str]) -> int: ...

    async def load(self, tenant_id: TenantId) -> dict[str, str]: ...


@runtime_checkable
class ReportStore(Protocol):
    """Per-version evolution/quality/stability reports.

    Kept out of `TaxonomyVersion` on purpose: a report is derived, is written
    once by the saga and read by dashboards, and changing its shape must not
    require a migration of the taxonomy itself.
    """

    async def put(
        self, tenant_id: TenantId, version_id: VersionId, kind: str, report: Mapping[str, object]
    ) -> None: ...

    async def get(self, tenant_id: TenantId, version_id: VersionId, kind: str) -> dict[str, object] | None: ...


@runtime_checkable
class EventPublisher(Protocol):
    """Fan-out of domain events. Must be safe to call with an empty batch."""

    async def publish(self, event: object) -> None: ...

    async def publish_batch(self, events: Sequence[object]) -> None: ...


@runtime_checkable
class Cache(Protocol):
    """Best-effort cache. Every method must fail soft - never raise upward."""

    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, *, ttl_seconds: int = 300) -> None: ...

    async def invalidate(self, prefix: str) -> None: ...


@runtime_checkable
class Embedder(Protocol):
    """Text to vectors. Sync on purpose: it is CPU work, not I/O."""

    def encode(self, text: str) -> Vector: ...

    def encode_batch(self, texts: Sequence[str]) -> tuple[Vector, ...]: ...

    def describe(self) -> dict[str, object]: ...


@runtime_checkable
class LabelGenerator(Protocol):
    """Names a cluster from its evidence. Must degrade, never fail the saga."""

    async def label(self, phrases: Sequence[str], examples: Sequence[str], *, hint: str = "") -> tuple[str, str]: ...


@runtime_checkable
class Judge(Protocol):
    """Scores a `(label, examples)` pair in [0, 1] with a one-line rationale."""

    async def score(self, label: str, examples: Sequence[str]) -> tuple[float, str]: ...


__all__ = [
    "AssignmentReadModel",
    "Cache",
    "Clock",
    "Embedder",
    "EventPublisher",
    "FeedbackRepository",
    "FixedClock",
    "GoldenSetStore",
    "Judge",
    "LabelGenerator",
    "OverrideStore",
    "ReportStore",
    "SystemClock",
    "TaxonomyStore",
]
