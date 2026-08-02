"""Redis cache adapter that is never allowed to break a request.

A cache is an optimisation. If Redis is slow, unreachable, or returns garbage,
the correct behaviour is to answer the request from the source of truth and move
on - so every method here swallows its exception, records the degradation, and
returns the "not cached" answer. The only thing a cache outage should change is
latency.

`redis.asyncio` is imported lazily inside `create()` so the package imports (and
the entire test suite runs) with no redis library installed at all.
"""

from __future__ import annotations

import time
from typing import Any

from ..config.settings import Settings
from ..observability.logging import get_logger
from ..observability.metrics import Metrics
from ..resilience import ResiliencePolicy

_log = get_logger(__name__)

DEGRADE_LOG_INTERVAL_SECONDS = 30.0


class RedisCache:
    """Best-effort cache. Never raises; degradation is counted, not propagated."""

    __slots__ = ("_client", "_last_warned", "_metrics", "_policy", "_prefix")

    def __init__(self, client: Any, policy: ResiliencePolicy, metrics: Metrics, prefix: str = "tf") -> None:
        self._client = client
        self._policy = policy
        self._metrics = metrics
        self._prefix = prefix
        self._last_warned = 0.0

    @classmethod
    def create(cls, settings: Settings, metrics: Metrics) -> RedisCache:
        from redis import asyncio as redis_asyncio  # noqa: PLC0415

        client = redis_asyncio.from_url(
            settings.redis_url,
            decode_responses=True,
            socket_timeout=settings.resilience.timeout_seconds,
            socket_connect_timeout=settings.resilience.timeout_seconds,
        )
        return cls(client, ResiliencePolicy(settings.resilience.to_policy_config()), metrics)

    def _degrade(self, operation: str, exc: Exception) -> None:
        """Count every degradation; log at most once per interval per process.

        Logging every miss during a Redis outage produces megabytes of identical
        lines and hides the one message that matters. The counter is the signal;
        the log line is the breadcrumb.
        """
        self._metrics.cache.labels(result="degraded").inc()
        now = time.monotonic()
        if now - self._last_warned >= DEGRADE_LOG_INTERVAL_SECONDS:
            self._last_warned = now
            _log.warning("cache degraded", extra={"operation": operation, "error": str(exc)})

    async def get(self, key: str) -> str | None:
        try:
            value = await self._policy.execute(lambda: self._client.get(key))
        except Exception as exc:  # noqa: BLE001 - a cache must never fail a read
            self._degrade("get", exc)
            return None
        self._metrics.cache.labels(result="hit" if value is not None else "miss").inc()
        return value

    async def set(self, key: str, value: str, *, ttl_seconds: int = 300) -> None:
        try:
            await self._policy.execute(lambda: self._client.set(key, value, ex=max(1, ttl_seconds)))
        except Exception as exc:  # noqa: BLE001
            self._degrade("set", exc)

    async def invalidate(self, prefix: str) -> None:
        """Invalidate by prefix with SCAN, never KEYS.

        `KEYS` is O(n) *and* blocks the single-threaded server for the duration.
        On a shared Redis that is an outage for every other tenant on the box.
        """
        try:
            await self._policy.execute(lambda: self._scan_delete(prefix))
        except Exception as exc:  # noqa: BLE001
            self._degrade("invalidate", exc)

    async def _scan_delete(self, prefix: str) -> None:
        cursor = 0
        while True:
            cursor, keys = await self._client.scan(cursor=cursor, match=f"{prefix}*", count=200)
            if keys:
                await self._client.delete(*keys)
            if cursor == 0:
                break

    async def aclose(self) -> None:
        close = getattr(self._client, "aclose", None) or getattr(self._client, "close", None)
        if close is not None:
            await close()


__all__ = ["RedisCache"]
