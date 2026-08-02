"""The Redis cache adapter.

There is exactly one invariant here and every test is a restatement of it: a
cache outage changes latency, never correctness. So a broken client must produce
a miss, not an exception - and the degradation must be *counted*, because an
uncounted silent fallback is how a service runs for a month at 10x the intended
database load without anyone noticing.
"""

from __future__ import annotations

from typing import Any

import pytest

from taxonomyforge.adapters.redisx import DEGRADE_LOG_INTERVAL_SECONDS, RedisCache
from taxonomyforge.observability.metrics import Metrics
from taxonomyforge.resilience import PolicyConfig, ResiliencePolicy, RetryPolicy


class FakeRedis:
    """A dictionary that can be told to break."""

    def __init__(self, *, fail: Exception | None = None) -> None:
        self.store: dict[str, str] = {}
        self.fail = fail
        self.deleted: list[tuple[str, ...]] = []
        self.closed = False
        self.scan_pages: list[tuple[int, list[str]]] = []

    def _guard(self) -> None:
        if self.fail is not None:
            raise self.fail

    async def get(self, key: str) -> str | None:
        self._guard()
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self._guard()
        self.store[key] = value
        self.last_ttl = ex

    async def scan(self, cursor: int = 0, match: str = "*", count: int = 200) -> tuple[int, list[str]]:
        self._guard()
        if self.scan_pages:
            return self.scan_pages.pop(0)
        prefix = match.rstrip("*")
        return 0, [key for key in self.store if key.startswith(prefix)]

    async def delete(self, *keys: str) -> None:
        self._guard()
        self.deleted.append(keys)
        for key in keys:
            self.store.pop(key, None)

    async def aclose(self) -> None:
        self.closed = True


def cache(client: Any, metrics: Metrics) -> RedisCache:
    policy = ResiliencePolicy(PolicyConfig(timeout_seconds=5.0, retry=RetryPolicy(max_attempts=1)))
    return RedisCache(client, policy, metrics)


def counter_value(metrics: Metrics, result: str) -> float:
    return metrics.registry.get_sample_value("tf_cache_total", {"result": result}) or 0.0


class TestHappyPath:
    async def test_a_stored_value_comes_back(self, metrics: Metrics) -> None:
        client = FakeRedis()
        subject = cache(client, metrics)
        await subject.set("tf:acme:top", "payload")
        assert await subject.get("tf:acme:top") == "payload"

    async def test_a_hit_and_a_miss_are_counted_separately(self, metrics: Metrics) -> None:
        subject = cache(FakeRedis(), metrics)
        await subject.set("k", "v")
        await subject.get("k")
        await subject.get("absent")
        assert counter_value(metrics, "hit") == 1.0
        assert counter_value(metrics, "miss") == 1.0

    async def test_a_ttl_is_always_at_least_one_second(self, metrics: Metrics) -> None:
        client = FakeRedis()
        await cache(client, metrics).set("k", "v", ttl_seconds=0)
        assert client.last_ttl == 1

    async def test_the_requested_ttl_is_passed_through(self, metrics: Metrics) -> None:
        client = FakeRedis()
        await cache(client, metrics).set("k", "v", ttl_seconds=900)
        assert client.last_ttl == 900


class TestInvalidation:
    async def test_invalidation_scans_rather_than_using_keys(self, metrics: Metrics) -> None:
        client = FakeRedis()
        subject = cache(client, metrics)
        await subject.set("tf:acme:a", "1")
        await subject.set("tf:acme:b", "2")
        await subject.set("tf:other:c", "3")
        await subject.invalidate("tf:acme")
        assert set(client.store) == {"tf:other:c"}

    async def test_it_follows_the_cursor_across_pages(self, metrics: Metrics) -> None:
        client = FakeRedis()
        client.scan_pages = [(7, ["a", "b"]), (0, ["c"])]
        await cache(client, metrics).invalidate("tf:acme")
        assert client.deleted == [("a", "b"), ("c",)]

    async def test_an_empty_page_deletes_nothing(self, metrics: Metrics) -> None:
        client = FakeRedis()
        client.scan_pages = [(0, [])]
        await cache(client, metrics).invalidate("tf:acme")
        assert client.deleted == []


class TestDegradation:
    async def test_a_failing_get_is_a_miss_not_an_exception(self, metrics: Metrics) -> None:
        assert await cache(FakeRedis(fail=ConnectionError("down")), metrics).get("k") is None

    async def test_a_failing_set_is_silent(self, metrics: Metrics) -> None:
        await cache(FakeRedis(fail=ConnectionError("down")), metrics).set("k", "v")

    async def test_a_failing_invalidate_is_silent(self, metrics: Metrics) -> None:
        await cache(FakeRedis(fail=ConnectionError("down")), metrics).invalidate("tf:acme")

    async def test_every_degradation_is_counted(self, metrics: Metrics) -> None:
        subject = cache(FakeRedis(fail=ConnectionError("down")), metrics)
        await subject.get("k")
        await subject.set("k", "v")
        await subject.invalidate("tf:")
        assert counter_value(metrics, "degraded") == 3.0

    async def test_a_degraded_read_is_never_counted_as_a_miss(self, metrics: Metrics) -> None:
        await cache(FakeRedis(fail=ConnectionError("down")), metrics).get("k")
        assert counter_value(metrics, "miss") == 0.0

    async def test_an_outage_logs_once_rather_than_once_per_call(self, metrics: Metrics, caplog) -> None:
        subject = cache(FakeRedis(fail=ConnectionError("down")), metrics)
        with caplog.at_level("WARNING"):
            for _ in range(20):
                await subject.get("k")
        assert len([record for record in caplog.records if "cache degraded" in record.message]) == 1

    async def test_the_log_interval_is_long_enough_to_be_useful(self) -> None:
        assert DEGRADE_LOG_INTERVAL_SECONDS >= 10.0

    @pytest.mark.parametrize("failure", [TimeoutError("slow"), ValueError("garbage reply"), RuntimeError("boom")])
    async def test_any_failure_shape_degrades_the_same_way(self, metrics: Metrics, failure: Exception) -> None:
        assert await cache(FakeRedis(fail=failure), metrics).get("k") is None


class TestShutdown:
    async def test_aclose_is_preferred_when_the_client_has_it(self, metrics: Metrics) -> None:
        client = FakeRedis()
        await cache(client, metrics).aclose()
        assert client.closed is True

    async def test_an_older_client_with_only_close_is_supported(self, metrics: Metrics) -> None:
        class LegacyClient:
            def __init__(self) -> None:
                self.closed = False

            async def close(self) -> None:
                self.closed = True

        client = LegacyClient()
        await cache(client, metrics).aclose()
        assert client.closed is True

    async def test_a_client_with_neither_is_not_an_error(self, metrics: Metrics) -> None:
        await cache(object(), metrics).aclose()
