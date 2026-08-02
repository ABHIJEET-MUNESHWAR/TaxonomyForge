"""Tenant sharding and time partitioning keys.

Two orthogonal splits, chosen from how the data is actually queried:

**Feedback records are hash-sharded by tenant.** This is a multi-tenant product;
every single query is already scoped to one tenant, so tenant is the natural
shard key and it gives perfect partition pruning for free. Hashing rather than
range-assigning tenants avoids the obvious hot spot where the three largest
customers land on one shard because their ids sort together.

**Within a shard, records are range-partitioned by creation month.** Feedback is
analysed in windows ("what changed this quarter"), retention is expressed in
months, and re-induction only ever reads a trailing window - all three become
partition pruning instead of a full scan.

The same functions back the in-memory adapter and the Postgres DDL, so a row
lands in the same logical shard in tests and in production.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime

from .errors import ValidationError


def shard_for(tenant_id: str, shards: int) -> int:
    """Stable, uniform shard assignment. Not `hash()` - that is salted per process."""
    if shards < 1:
        raise ValidationError("shards must be >= 1")
    if not tenant_id:
        raise ValidationError("tenant_id must not be empty")
    digest = hashlib.blake2b(tenant_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") % shards


def month_key(moment: datetime | date) -> int:
    """`YYYYMM` as an integer - sortable, range-partitionable, human readable."""
    return moment.year * 100 + moment.month


def month_range(start: datetime | date, end: datetime | date) -> tuple[int, ...]:
    """Every month partition covering `[start, end]` inclusive."""
    first, last = month_key(start), month_key(end)
    if last < first:
        raise ValidationError("end must not precede start")
    keys: list[int] = []
    year, month = start.year, start.month
    while year * 100 + month <= last:
        keys.append(year * 100 + month)
        month += 1
        if month > 12:
            month = 1
            year += 1
    return tuple(keys)


@dataclass(frozen=True, slots=True)
class PartitionPlan:
    """Which shard and which month partitions a windowed query must touch."""

    shard: int
    months: tuple[int, ...]

    @property
    def touched(self) -> int:
        return len(self.months)

    def as_dict(self) -> dict[str, object]:
        return {"shard": self.shard, "months": list(self.months), "touched": self.touched}


def plan_partitions(tenant_id: str, start: datetime | date, end: datetime | date, shards: int = 4) -> PartitionPlan:
    return PartitionPlan(shard=shard_for(tenant_id, shards), months=month_range(start, end))


def shard_occupancy(tenant_ids: list[str], shards: int) -> dict[int, int]:
    """Tenants per shard - the input to the skew check in the readiness probe."""
    counts = {index: 0 for index in range(shards)}
    for tenant_id in tenant_ids:
        counts[shard_for(tenant_id, shards)] += 1
    return counts


def skew_ratio(distribution: dict[int, int]) -> float:
    """max/mean shard occupancy. 1.0 is perfect; > 1.5 is worth investigating."""
    if not distribution:
        return 1.0
    values = list(distribution.values())
    total = sum(values)
    if total == 0:
        return 1.0
    mean = total / len(values)
    return max(values) / mean
