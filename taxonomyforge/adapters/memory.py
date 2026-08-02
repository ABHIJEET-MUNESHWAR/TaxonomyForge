"""In-memory adapters: the reference implementation of every port.

These are not test doubles. They are the default production adapters for a
single-node deployment and the thing `container.py` falls back to whenever an
infrastructure URL is absent, which is what makes "clone and run" work with no
Postgres, no Kafka and no Redis.

Two properties are taken as seriously here as in the SQL adapter:

*Concurrency.* Feedback is sharded by tenant and each shard has its own
`asyncio.Lock`. Two tenants ingesting at once never contend; the same tenant
ingesting twice is serialised, so the idempotency ledger cannot be raced into
double-counting a batch.

*The single-promoted invariant.* At most one version per tenant may be PROMOTED.
It is enforced inside the lock in `set_status`, exactly as the partial unique
index enforces it in `db/migrations/0001_init.sql`. Two implementations, one
invariant, stated in both places.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime

from ..domain.model import (
    Assignment,
    FeedbackRecord,
    NodeId,
    RecordId,
    TaxonomyVersion,
    TenantId,
    VersionId,
    VersionStatus,
)
from ..domain.overrides import Override
from ..domain.partition import month_key, shard_for


class InMemoryFeedbackRepository:
    """Shard-locked, append-only feedback storage with idempotent writes."""

    __slots__ = ("_locks", "_records", "_seen", "_shards")

    def __init__(self, shards: int = 4) -> None:
        self._shards = max(1, shards)
        self._records: dict[str, list[FeedbackRecord]] = defaultdict(list)
        self._seen: dict[str, set[str]] = defaultdict(set)
        self._locks = [asyncio.Lock() for _ in range(self._shards)]

    def _lock(self, tenant_id: TenantId) -> asyncio.Lock:
        return self._locks[shard_for(tenant_id.value, self._shards)]

    async def add(self, records: Sequence[FeedbackRecord]) -> int:
        if not records:
            return 0
        by_tenant: dict[str, list[FeedbackRecord]] = defaultdict(list)
        for record in records:
            by_tenant[record.tenant_id.value].append(record)
        stored = 0
        for tenant_value, batch in by_tenant.items():
            async with self._lock(TenantId(tenant_value)):
                seen = self._seen[tenant_value]
                bucket = self._records[tenant_value]
                for record in batch:
                    if record.id.value in seen:
                        continue
                    seen.add(record.id.value)
                    bucket.append(record)
                    stored += 1
        return stored

    async def list_for_tenant(
        self, tenant_id: TenantId, *, since: datetime | None = None, limit: int = 10_000
    ) -> tuple[FeedbackRecord, ...]:
        async with self._lock(tenant_id):
            rows = list(self._records.get(tenant_id.value, ()))
        if since is not None:
            rows = [row for row in rows if row.created_at >= since]
        rows.sort(key=lambda record: (record.created_at, record.id.value))
        return tuple(rows[:limit])

    async def get(self, tenant_id: TenantId, record_id: RecordId) -> FeedbackRecord | None:
        async with self._lock(tenant_id):
            for record in self._records.get(tenant_id.value, ()):
                if record.id == record_id:
                    return record
        return None

    async def count(self, tenant_id: TenantId) -> int:
        async with self._lock(tenant_id):
            return len(self._records.get(tenant_id.value, ()))


class InMemoryTaxonomyStore:
    """Versioned taxonomies with the single-promoted invariant enforced."""

    __slots__ = ("_lock", "_versions")

    def __init__(self) -> None:
        self._versions: dict[str, dict[str, TaxonomyVersion]] = defaultdict(dict)
        self._lock = asyncio.Lock()

    async def save(self, version: TaxonomyVersion) -> None:
        async with self._lock:
            self._versions[version.tenant_id.value][version.id.value] = version

    async def get(self, tenant_id: TenantId, version_id: VersionId) -> TaxonomyVersion | None:
        async with self._lock:
            return self._versions.get(tenant_id.value, {}).get(version_id.value)

    async def promoted(self, tenant_id: TenantId) -> TaxonomyVersion | None:
        async with self._lock:
            for version in self._versions.get(tenant_id.value, {}).values():
                if version.status is VersionStatus.PROMOTED:
                    return version
        return None

    async def list_versions(self, tenant_id: TenantId, *, limit: int = 50) -> tuple[TaxonomyVersion, ...]:
        async with self._lock:
            rows = list(self._versions.get(tenant_id.value, {}).values())
        rows.sort(key=lambda version: (version.created_at, version.id.value), reverse=True)
        return tuple(rows[:limit])

    async def set_status(self, tenant_id: TenantId, version_id: VersionId, status: VersionStatus) -> None:
        async with self._lock:
            bucket = self._versions.get(tenant_id.value, {})
            current = bucket.get(version_id.value)
            if current is None:
                return
            if status is VersionStatus.PROMOTED:
                for key, other in list(bucket.items()):
                    if key != version_id.value and other.status is VersionStatus.PROMOTED:
                        bucket[key] = other.with_status(VersionStatus.SUPERSEDED)
            bucket[version_id.value] = current.with_status(status)


class InMemoryAssignmentReadModel:
    """The CQRS read side, rebuilt wholesale on promotion."""

    __slots__ = ("_by_record", "_lock", "_rows", "_timestamps")

    def __init__(self) -> None:
        self._rows: dict[str, list[Assignment]] = defaultdict(list)
        self._by_record: dict[str, dict[str, list[Assignment]]] = defaultdict(lambda: defaultdict(list))
        self._timestamps: dict[str, dict[str, int]] = defaultdict(dict)
        self._lock = asyncio.Lock()

    async def replace(self, tenant_id: TenantId, version_id: VersionId, assignments: Sequence[Assignment]) -> None:
        # Whole-projection replacement rather than an upsert loop: it is atomic
        # under the lock, and it cannot leave rows from a superseded version
        # behind to poison every aggregate.
        rows = [assignment for assignment in assignments if not assignment.abstained]
        index: dict[str, list[Assignment]] = defaultdict(list)
        for assignment in rows:
            index[assignment.record_id.value].append(assignment)
        async with self._lock:
            self._rows[tenant_id.value] = rows
            self._by_record[tenant_id.value] = index

    async def observe_times(self, tenant_id: TenantId, times: Mapping[str, datetime]) -> None:
        """Record when each record arrived so `trend` can bucket by month."""
        async with self._lock:
            bucket = self._timestamps[tenant_id.value]
            for record_id, moment in times.items():
                bucket[record_id] = month_key(moment)

    async def for_record(self, tenant_id: TenantId, record_id: RecordId) -> tuple[Assignment, ...]:
        async with self._lock:
            return tuple(self._by_record.get(tenant_id.value, {}).get(record_id.value, ()))

    async def top_nodes(self, tenant_id: TenantId, *, limit: int = 10) -> tuple[tuple[NodeId, int], ...]:
        async with self._lock:
            rows = list(self._rows.get(tenant_id.value, ()))
        counts: dict[str, int] = defaultdict(int)
        for assignment in rows:
            counts[assignment.node_id.value] += 1
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return tuple((NodeId(node_id), count) for node_id, count in ordered[:limit])

    async def trend(self, tenant_id: TenantId, node_id: NodeId, *, buckets: int = 6) -> tuple[tuple[int, int], ...]:
        async with self._lock:
            rows = list(self._rows.get(tenant_id.value, ()))
            times = dict(self._timestamps.get(tenant_id.value, {}))
        counts: dict[int, int] = defaultdict(int)
        for assignment in rows:
            if assignment.node_id != node_id:
                continue
            key = times.get(assignment.record_id.value)
            if key is not None:
                counts[key] += 1
        ordered = sorted(counts.items(), reverse=True)[:buckets]
        return tuple(sorted(ordered))


class InMemoryOverrideStore:
    """Append-only analyst decision log."""

    __slots__ = ("_lock", "_rows")

    def __init__(self) -> None:
        self._rows: dict[str, list[Override]] = defaultdict(list)
        self._lock = asyncio.Lock()

    async def append(self, override: Override) -> None:
        async with self._lock:
            self._rows[override.tenant_id.value].append(override)

    async def list_for_tenant(self, tenant_id: TenantId) -> tuple[Override, ...]:
        async with self._lock:
            return tuple(sorted(self._rows.get(tenant_id.value, ()), key=lambda item: item.sort_key))


class InMemoryGoldenSetStore:
    """Human-verified labels. Later registrations win, by design."""

    __slots__ = ("_lock", "_rows")

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, str]] = defaultdict(dict)
        self._lock = asyncio.Lock()

    async def register(self, tenant_id: TenantId, labels: Mapping[str, str]) -> int:
        async with self._lock:
            self._rows[tenant_id.value].update(labels)
            return len(self._rows[tenant_id.value])

    async def load(self, tenant_id: TenantId) -> dict[str, str]:
        async with self._lock:
            return dict(self._rows.get(tenant_id.value, {}))


class InMemoryReportStore:
    """Derived per-version reports, keyed `(tenant, version, kind)`."""

    __slots__ = ("_lock", "_rows")

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str, str], dict] = {}
        self._lock = asyncio.Lock()

    async def put(self, tenant_id: TenantId, version_id: VersionId, kind: str, report: Mapping[str, object]) -> None:
        async with self._lock:
            self._rows[(tenant_id.value, version_id.value, kind)] = dict(report)

    async def get(self, tenant_id: TenantId, version_id: VersionId, kind: str) -> dict[str, object] | None:
        async with self._lock:
            found = self._rows.get((tenant_id.value, version_id.value, kind))
            return dict(found) if found is not None else None


class InMemoryCache:
    """A tiny TTL cache. Fails soft: a cache is never allowed to break a read."""

    __slots__ = ("_clock", "_lock", "_rows")

    def __init__(self, clock=None) -> None:  # noqa: ANN001 - any callable returning a datetime
        from ..app.ports import SystemClock  # noqa: PLC0415

        self._clock = clock or SystemClock()
        self._rows: dict[str, tuple[str, float]] = {}
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> str | None:
        async with self._lock:
            entry = self._rows.get(key)
            if entry is None:
                return None
            value, expires_at = entry
            if expires_at <= self._clock.now().timestamp():
                self._rows.pop(key, None)
                return None
            return value

    async def set(self, key: str, value: str, *, ttl_seconds: int = 300) -> None:
        async with self._lock:
            self._rows[key] = (value, self._clock.now().timestamp() + max(0, ttl_seconds))

    async def invalidate(self, prefix: str) -> None:
        async with self._lock:
            for key in [key for key in self._rows if key.startswith(prefix)]:
                self._rows.pop(key, None)


class NullCache:
    """The cache you get when caching is disabled. Every method is a no-op."""

    __slots__ = ()

    async def get(self, key: str) -> str | None:
        return None

    async def set(self, key: str, value: str, *, ttl_seconds: int = 300) -> None:
        return None

    async def invalidate(self, prefix: str) -> None:
        return None


__all__ = [
    "InMemoryAssignmentReadModel",
    "InMemoryCache",
    "InMemoryFeedbackRepository",
    "InMemoryGoldenSetStore",
    "InMemoryOverrideStore",
    "InMemoryReportStore",
    "InMemoryTaxonomyStore",
    "NullCache",
]
