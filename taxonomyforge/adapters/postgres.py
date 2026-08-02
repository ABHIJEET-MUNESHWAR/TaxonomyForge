"""PostgreSQL adapter over asyncpg, with tenant sharding and time partitioning.

Layout choices and why:

*Hash-shard on tenant.* Feedback volume is wildly skewed - one enterprise tenant
can outweigh a thousand small ones. Hashing the tenant id into a fixed number of
shards keeps each partition's size bounded and makes every query for one tenant
touch exactly one partition (partition pruning), which is the whole point.

*Range-subpartition on month.* Every analytical query in this product is
"the last N months". A month range partition turns those into a scan of two or
three partitions instead of the full table, and makes retention a `DROP
PARTITION` instead of a `DELETE` that bloats the heap.

*One published version, enforced by the database.* A partial unique index on
`(tenant_id) WHERE status = 'promoted'` makes the invariant impossible to break
even if two promotions race - the second one gets a constraint violation, not a
corrupted read model.

`asyncpg` is imported lazily inside `connect()` so this module can be imported,
type-checked and partially unit-tested with no driver and no database.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from ..config.settings import Settings
from ..domain.errors import UpstreamUnavailableError
from ..domain.model import (
    Assignment,
    FeedbackRecord,
    NodeId,
    NodeOrigin,
    RecordId,
    SourceKind,
    TaxonomyNode,
    TaxonomyVersion,
    TenantId,
    Vector,
    VersionId,
    VersionStatus,
)
from ..domain.partition import shard_for
from ..observability.logging import get_logger
from ..resilience import ResiliencePolicy

_log = get_logger(__name__)

INSERT_FEEDBACK = """
INSERT INTO feedback_record (shard, tenant_id, record_id, body, source, language, metadata, created_at)
VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8)
ON CONFLICT (shard, tenant_id, record_id, created_at) DO NOTHING
"""

SELECT_FEEDBACK = """
SELECT record_id, body, source, language, metadata, created_at
FROM feedback_record
WHERE shard = $1 AND tenant_id = $2 AND ($3::timestamptz IS NULL OR created_at >= $3)
ORDER BY created_at, record_id
LIMIT $4
"""

SELECT_ONE_FEEDBACK = """
SELECT record_id, body, source, language, metadata, created_at
FROM feedback_record
WHERE shard = $1 AND tenant_id = $2 AND record_id = $3
LIMIT 1
"""

COUNT_FEEDBACK = "SELECT count(*) FROM feedback_record WHERE shard = $1 AND tenant_id = $2"

UPSERT_VERSION = """
INSERT INTO taxonomy_version (tenant_id, version_id, status, parent_version_id, nodes, created_at)
VALUES ($1, $2, $3, $4, $5::jsonb, $6)
ON CONFLICT (tenant_id, version_id)
DO UPDATE SET status = EXCLUDED.status, nodes = EXCLUDED.nodes
"""

SELECT_VERSION = """
SELECT tenant_id, version_id, status, parent_version_id, nodes, created_at
FROM taxonomy_version WHERE tenant_id = $1 AND version_id = $2
"""

SELECT_PROMOTED = """
SELECT tenant_id, version_id, status, parent_version_id, nodes, created_at
FROM taxonomy_version WHERE tenant_id = $1 AND status = 'promoted' LIMIT 1
"""

LIST_VERSIONS = """
SELECT tenant_id, version_id, status, parent_version_id, nodes, created_at
FROM taxonomy_version WHERE tenant_id = $1 ORDER BY created_at DESC LIMIT $2
"""

SET_STATUS = "UPDATE taxonomy_version SET status = $3 WHERE tenant_id = $1 AND version_id = $2"

DEMOTE_OTHERS = """
UPDATE taxonomy_version SET status = 'superseded'
WHERE tenant_id = $1 AND version_id <> $2 AND status = 'promoted'
"""

DELETE_ASSIGNMENTS = "DELETE FROM assignment WHERE tenant_id = $1"

INSERT_ASSIGNMENT = """
INSERT INTO assignment (tenant_id, version_id, record_id, node_id, raw_score, confidence, abstained)
VALUES ($1, $2, $3, $4, $5, $6, $7)
"""

SELECT_ASSIGNMENTS = """
SELECT record_id, node_id, raw_score, confidence, abstained
FROM assignment WHERE tenant_id = $1 AND record_id = $2
"""

TOP_NODES = """
SELECT node_id, count(*) AS total
FROM assignment WHERE tenant_id = $1 AND NOT abstained
GROUP BY node_id ORDER BY total DESC, node_id LIMIT $2
"""

TREND = """
SELECT to_char(f.created_at, 'YYYYMM')::int AS bucket, count(*) AS total
FROM assignment a JOIN feedback_record f ON f.tenant_id = a.tenant_id AND f.record_id = a.record_id
WHERE a.tenant_id = $1 AND a.node_id = $2 AND NOT a.abstained
GROUP BY bucket ORDER BY bucket DESC LIMIT $3
"""

INSERT_OVERRIDE = """
INSERT INTO analyst_override (tenant_id, override_id, kind, payload, created_at)
VALUES ($1, $2, $3, $4::jsonb, $5)
ON CONFLICT (tenant_id, override_id) DO NOTHING
"""

LIST_OVERRIDES = """
SELECT payload FROM analyst_override WHERE tenant_id = $1 ORDER BY created_at, override_id
"""

UPSERT_GOLDEN = """
INSERT INTO golden_label (tenant_id, record_id, node_id) VALUES ($1, $2, $3)
ON CONFLICT (tenant_id, record_id) DO UPDATE SET node_id = EXCLUDED.node_id
"""

COUNT_GOLDEN = "SELECT count(*) FROM golden_label WHERE tenant_id = $1"

SELECT_GOLDEN = "SELECT record_id, node_id FROM golden_label WHERE tenant_id = $1"

UPSERT_REPORT = """
INSERT INTO version_report (tenant_id, version_id, kind, payload) VALUES ($1, $2, $3, $4::jsonb)
ON CONFLICT (tenant_id, version_id, kind) DO UPDATE SET payload = EXCLUDED.payload
"""

SELECT_REPORT = "SELECT payload FROM version_report WHERE tenant_id = $1 AND version_id = $2 AND kind = $3"


class PostgresRepository:
    """Every port that needs durable storage, backed by one connection pool.

    One class rather than six because they share a pool, a resilience policy and
    a transaction boundary. The *ports* stay separate, so nothing downstream can
    tell - and a future split into six adapters needs no change above this line.
    """

    __slots__ = ("_pool", "_policy", "_shards")

    def __init__(self, pool: Any, policy: ResiliencePolicy, shards: int = 4) -> None:
        self._pool = pool
        self._policy = policy
        self._shards = max(1, shards)

    @classmethod
    async def connect(cls, settings: Settings) -> PostgresRepository:
        import asyncpg  # noqa: PLC0415

        pool = await asyncpg.create_pool(
            dsn=settings.database_url,
            min_size=settings.db_pool_min,
            max_size=settings.db_pool_max,
            command_timeout=settings.resilience.timeout_seconds,
        )
        _log.info("postgres pool ready", extra={"shards": settings.db_shards})
        return cls(pool, ResiliencePolicy(settings.resilience.to_policy_config()), settings.db_shards)

    def _shard(self, tenant_id: TenantId) -> int:
        return shard_for(tenant_id.value, self._shards)

    async def _run(self, operation) -> Any:  # noqa: ANN001 - any zero-arg coroutine factory
        try:
            return await self._policy.execute(operation)
        except Exception as exc:
            raise UpstreamUnavailableError("database is unavailable", details={"error": str(exc)}) from exc

    async def _fetch(self, sql: str, *args: Any) -> list[Any]:
        async def operation() -> list[Any]:
            async with self._pool.acquire() as connection:
                return await connection.fetch(sql, *args)

        return await self._run(operation)

    async def _fetch_value(self, sql: str, *args: Any) -> Any:
        async def operation() -> Any:
            async with self._pool.acquire() as connection:
                return await connection.fetchval(sql, *args)

        return await self._run(operation)

    async def _execute(self, sql: str, *args: Any) -> None:
        async def operation() -> None:
            async with self._pool.acquire() as connection:
                await connection.execute(sql, *args)

        await self._run(operation)

    async def _execute_many(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        if not rows:
            return

        async def operation() -> None:
            async with self._pool.acquire() as connection, connection.transaction():
                await connection.executemany(sql, rows)

        await self._run(operation)

    # ------------------------------------------------------------- feedback #

    async def add(self, records: Sequence[FeedbackRecord]) -> int:
        rows = [
            (
                self._shard(record.tenant_id),
                record.tenant_id.value,
                record.id.value,
                record.text,
                record.source.value,
                record.language,
                json.dumps(dict(record.metadata)),
                record.created_at,
            )
            for record in records
        ]
        before = await self.count(records[0].tenant_id) if records else 0
        await self._execute_many(INSERT_FEEDBACK, rows)
        after = await self.count(records[0].tenant_id) if records else 0
        return max(0, after - before)

    async def list_for_tenant(
        self, tenant_id: TenantId, *, since: datetime | None = None, limit: int = 10_000
    ) -> tuple[FeedbackRecord, ...]:
        rows = await self._fetch(SELECT_FEEDBACK, self._shard(tenant_id), tenant_id.value, since, limit)
        return tuple(_to_record(tenant_id, row) for row in rows)

    async def get(self, tenant_id: TenantId, record_id: RecordId) -> FeedbackRecord | None:
        rows = await self._fetch(SELECT_ONE_FEEDBACK, self._shard(tenant_id), tenant_id.value, record_id.value)
        return _to_record(tenant_id, rows[0]) if rows else None

    async def count(self, tenant_id: TenantId) -> int:
        return int(await self._fetch_value(COUNT_FEEDBACK, self._shard(tenant_id), tenant_id.value) or 0)

    # ------------------------------------------------------------ taxonomies #

    async def save(self, version: TaxonomyVersion) -> None:
        await self._execute(
            UPSERT_VERSION,
            version.tenant_id.value,
            version.id.value,
            version.status.value,
            version.parent_version_id.value if version.parent_version_id else None,
            json.dumps([node.as_row() for node in version.nodes]),
            version.created_at,
        )

    async def get_version(self, tenant_id: TenantId, version_id: VersionId) -> TaxonomyVersion | None:
        rows = await self._fetch(SELECT_VERSION, tenant_id.value, version_id.value)
        return _to_version(rows[0]) if rows else None

    async def promoted(self, tenant_id: TenantId) -> TaxonomyVersion | None:
        rows = await self._fetch(SELECT_PROMOTED, tenant_id.value)
        return _to_version(rows[0]) if rows else None

    async def list_versions(self, tenant_id: TenantId, *, limit: int = 50) -> tuple[TaxonomyVersion, ...]:
        rows = await self._fetch(LIST_VERSIONS, tenant_id.value, limit)
        return tuple(_to_version(row) for row in rows)

    async def set_status(self, tenant_id: TenantId, version_id: VersionId, status: VersionStatus) -> None:
        if status is VersionStatus.PROMOTED:
            await self._execute(DEMOTE_OTHERS, tenant_id.value, version_id.value)
        await self._execute(SET_STATUS, tenant_id.value, version_id.value, status.value)

    # ---------------------------------------------------------- assignments #

    async def replace(self, tenant_id: TenantId, version_id: VersionId, assignments: Sequence[Assignment]) -> None:
        await self._execute(DELETE_ASSIGNMENTS, tenant_id.value)
        await self._execute_many(
            INSERT_ASSIGNMENT,
            [
                (
                    tenant_id.value,
                    version_id.value,
                    assignment.record_id.value,
                    assignment.node_id.value,
                    assignment.raw_score,
                    assignment.confidence,
                    assignment.abstained,
                )
                for assignment in assignments
            ],
        )

    async def for_record(self, tenant_id: TenantId, record_id: RecordId) -> tuple[Assignment, ...]:
        rows = await self._fetch(SELECT_ASSIGNMENTS, tenant_id.value, record_id.value)
        return tuple(
            Assignment(
                record_id=RecordId(row["record_id"]),
                node_id=NodeId(row["node_id"]),
                raw_score=float(row["raw_score"]),
                confidence=float(row["confidence"]),
                abstained=bool(row["abstained"]),
            )
            for row in rows
        )

    async def top_nodes(self, tenant_id: TenantId, *, limit: int = 10) -> tuple[tuple[NodeId, int], ...]:
        rows = await self._fetch(TOP_NODES, tenant_id.value, limit)
        return tuple((NodeId(row["node_id"]), int(row["total"])) for row in rows)

    async def trend(self, tenant_id: TenantId, node_id: NodeId, *, buckets: int = 6) -> tuple[tuple[int, int], ...]:
        rows = await self._fetch(TREND, tenant_id.value, node_id.value, buckets)
        return tuple(sorted((int(row["bucket"]), int(row["total"])) for row in rows))

    # ------------------------------------------------- overrides and golden #

    async def append(self, override: Any) -> None:
        await self._execute(
            INSERT_OVERRIDE,
            override.tenant_id.value,
            override.id,
            override.kind.value,
            json.dumps(override.as_dict()),
            override.created_at,
        )

    async def list_overrides(self, tenant_id: TenantId) -> tuple[Any, ...]:
        from ..domain.overrides import Override, OverrideKind  # noqa: PLC0415

        rows = await self._fetch(LIST_OVERRIDES, tenant_id.value)
        result = []
        for row in rows:
            payload = json.loads(row["payload"]) if isinstance(row["payload"], str) else dict(row["payload"])
            result.append(
                Override(
                    id=payload["id"],
                    tenant_id=TenantId(payload["tenant_id"]),
                    kind=OverrideKind(payload["kind"]),
                    created_at=datetime.fromisoformat(payload["created_at"]),
                    author=payload.get("author", "analyst"),
                    node_ids=tuple(NodeId(value) for value in payload.get("node_ids", ())),
                    record_id=RecordId(payload["record_id"]) if payload.get("record_id") else None,
                    label=payload.get("label", ""),
                    labels=tuple(payload.get("labels", ())),
                    note=payload.get("note", ""),
                )
            )
        return tuple(result)

    async def register(self, tenant_id: TenantId, labels: Mapping[str, str]) -> int:
        await self._execute_many(
            UPSERT_GOLDEN, [(tenant_id.value, record_id, node_id) for record_id, node_id in labels.items()]
        )
        return int(await self._fetch_value(COUNT_GOLDEN, tenant_id.value) or 0)

    async def load(self, tenant_id: TenantId) -> dict[str, str]:
        rows = await self._fetch(SELECT_GOLDEN, tenant_id.value)
        return {row["record_id"]: row["node_id"] for row in rows}

    # ---------------------------------------------------------------- reports #

    async def put(self, tenant_id: TenantId, version_id: VersionId, kind: str, report: Mapping[str, object]) -> None:
        await self._execute(UPSERT_REPORT, tenant_id.value, version_id.value, kind, json.dumps(dict(report)))

    async def get_report(self, tenant_id: TenantId, version_id: VersionId, kind: str) -> dict[str, object] | None:
        rows = await self._fetch(SELECT_REPORT, tenant_id.value, version_id.value, kind)
        if not rows:
            return None
        payload = rows[0]["payload"]
        return json.loads(payload) if isinstance(payload, str) else dict(payload)

    async def aclose(self) -> None:
        await self._pool.close()


def _to_record(tenant_id: TenantId, row: Mapping[str, Any]) -> FeedbackRecord:
    metadata = row["metadata"]
    return FeedbackRecord(
        id=RecordId(row["record_id"]),
        tenant_id=tenant_id,
        text=row["body"],
        source=SourceKind.parse(row["source"]),
        created_at=row["created_at"],
        language=row["language"],
        metadata=json.loads(metadata) if isinstance(metadata, str) else dict(metadata or {}),
    )


def _to_version(row: Mapping[str, Any]) -> TaxonomyVersion:
    payload = row["nodes"]
    nodes = json.loads(payload) if isinstance(payload, str) else list(payload or [])
    parent = row["parent_version_id"]
    return TaxonomyVersion(
        id=VersionId(row["version_id"]),
        tenant_id=TenantId(row["tenant_id"]),
        nodes=tuple(_to_node(item, row["version_id"]) for item in nodes),
        created_at=row["created_at"],
        parent_version_id=VersionId(parent) if parent else None,
        status=VersionStatus(row["status"]),
    )


def _to_node(payload: Mapping[str, Any], version_id: str) -> TaxonomyNode:
    parent = payload.get("parent_id")
    return TaxonomyNode(
        id=NodeId(payload["id"]),
        label=payload["label"],
        description=payload.get("description", ""),
        centroid=Vector.of(payload["centroid"]),
        version_id=VersionId(version_id),
        parent_id=NodeId(parent) if parent else None,
        level=int(payload.get("level", 0)),
        size=int(payload.get("size", 0)),
        origin=NodeOrigin(payload.get("origin", "induced")),
    )


__all__ = ["PostgresRepository"]
