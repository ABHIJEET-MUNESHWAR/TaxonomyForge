"""The Postgres adapter, driven by a fake pool.

Testing this against a real database would test asyncpg, not this module. What
*is* worth testing is everything this module does around the driver: shard
selection, JSON round-tripping of nodes and overrides, the row-to-domain mappers,
and - most importantly - that a driver failure of any shape becomes one typed
`UpstreamUnavailableError` rather than leaking asyncpg's exception hierarchy into
the application layer.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from taxonomyforge.adapters.postgres import PostgresRepository
from taxonomyforge.domain.errors import UpstreamUnavailableError
from taxonomyforge.domain.model import (
    Assignment,
    FeedbackRecord,
    NodeId,
    RecordId,
    SourceKind,
    TenantId,
    VersionId,
    VersionStatus,
)
from taxonomyforge.domain.overrides import Override, OverrideKind
from taxonomyforge.resilience import PolicyConfig, ResiliencePolicy, RetryPolicy

from ..conftest import make_node, make_version

TENANT = TenantId("acme")
NOW = datetime(2024, 1, 1, tzinfo=UTC)


class FakeConnection:
    def __init__(self, owner: FakePool) -> None:
        self._owner = owner

    async def fetch(self, sql: str, *args: Any) -> list[dict]:
        self._owner.record("fetch", sql, args)
        return self._owner.next_rows()

    async def fetchval(self, sql: str, *args: Any) -> Any:
        self._owner.record("fetchval", sql, args)
        return self._owner.next_value()

    async def execute(self, sql: str, *args: Any) -> None:
        self._owner.record("execute", sql, args)

    async def executemany(self, sql: str, rows: Any) -> None:
        self._owner.record("executemany", sql, tuple(rows))

    def transaction(self):  # noqa: ANN201 - mimics asyncpg's context manager
        return _Null()


class _Null:
    async def __aenter__(self):  # noqa: ANN204
        return self

    async def __aexit__(self, *exc: object) -> bool:
        return False


class FakePool:
    """The smallest thing that behaves like an asyncpg pool."""

    def __init__(self, *, rows: list[list[dict]] | None = None, values: list[Any] | None = None) -> None:
        self.rows = rows or []
        self.values = values or []
        self.calls: list[tuple[str, str, tuple]] = []
        self.closed = False
        self.fail: Exception | None = None

    def record(self, kind: str, sql: str, args: tuple) -> None:
        if self.fail is not None:
            raise self.fail
        self.calls.append((kind, sql, args))

    def next_rows(self) -> list[dict]:
        return self.rows.pop(0) if self.rows else []

    def next_value(self) -> Any:
        return self.values.pop(0) if self.values else 0

    def acquire(self):  # noqa: ANN201
        pool = self

        class _Acquire:
            async def __aenter__(self):  # noqa: ANN204
                return FakeConnection(pool)

            async def __aexit__(self, *exc: object) -> bool:
                return False

        return _Acquire()

    async def close(self) -> None:
        self.closed = True

    def sql_for(self, index: int) -> str:
        return self.calls[index][1]


def repo(pool: FakePool, shards: int = 4) -> PostgresRepository:
    # No retries: a test that exercises the failure path should not wait for a
    # backoff schedule it is not testing.
    policy = ResiliencePolicy(PolicyConfig(timeout_seconds=5.0, retry=RetryPolicy(max_attempts=1)))
    return PostgresRepository(pool, policy, shards)


def feedback(record_id: str = "r-1") -> FeedbackRecord:
    return FeedbackRecord(
        id=RecordId(record_id),
        tenant_id=TENANT,
        text="the csv export fails for large reports",
        source=SourceKind.SUPPORT_TICKET,
        created_at=NOW,
        language="en",
    )


class TestSharding:
    def test_a_tenant_always_lands_on_the_same_shard(self) -> None:
        repository = repo(FakePool())
        assert repository._shard(TENANT) == repository._shard(TENANT)  # noqa: SLF001

    def test_shards_stay_inside_the_configured_range(self) -> None:
        repository = repo(FakePool(), shards=8)
        for name in ("acme", "globex", "initech", "umbrella", "hooli"):
            assert 0 <= repository._shard(TenantId(name)) < 8  # noqa: SLF001

    def test_a_zero_shard_count_is_floored_to_one(self) -> None:
        assert repo(FakePool(), shards=0)._shard(TENANT) == 0  # noqa: SLF001


class TestFeedback:
    async def test_add_reports_how_many_rows_were_actually_new(self) -> None:
        pool = FakePool(values=[3, 5])
        assert await repo(pool).add([feedback()]) == 2

    async def test_a_duplicate_only_batch_reports_zero(self) -> None:
        pool = FakePool(values=[5, 5])
        assert await repo(pool).add([feedback()]) == 0

    async def test_an_empty_batch_touches_nothing(self) -> None:
        pool = FakePool()
        assert await repo(pool).add([]) == 0
        assert pool.calls == []

    async def test_rows_are_mapped_back_into_domain_records(self) -> None:
        pool = FakePool(
            rows=[
                [
                    {
                        "record_id": "r-1",
                        "body": "the csv export fails",
                        "source": "support_ticket",
                        "created_at": NOW,
                        "language": "en",
                        "metadata": json.dumps({"plan": "pro"}),
                    }
                ]
            ]
        )
        records = await repo(pool).list_for_tenant(TENANT)
        assert records[0].id == RecordId("r-1")
        assert records[0].source is SourceKind.SUPPORT_TICKET
        assert records[0].metadata == {"plan": "pro"}

    async def test_metadata_already_decoded_by_the_driver_is_accepted(self) -> None:
        pool = FakePool(
            rows=[
                [
                    {
                        "record_id": "r-1",
                        "body": "x",
                        "source": "chat",
                        "created_at": NOW,
                        "language": "en",
                        "metadata": {"plan": "free"},
                    }
                ]
            ]
        )
        assert (await repo(pool).list_for_tenant(TENANT))[0].metadata == {"plan": "free"}

    async def test_a_missing_record_is_none_not_an_error(self) -> None:
        assert await repo(FakePool()).get(TENANT, RecordId("ghost")) is None

    async def test_count_coerces_a_null_to_zero(self) -> None:
        assert await repo(FakePool(values=[None])).count(TENANT) == 0


class TestVersions:
    async def test_saving_serialises_the_nodes_as_json(self) -> None:
        pool = FakePool()
        version = make_version(nodes=(make_node("n-1", "Export failures", [1.0, 0.0]),))
        await repo(pool).save(version)
        payload = json.loads(pool.calls[0][2][4])
        assert payload[0]["label"] == "Export failures"

    async def test_the_centroid_is_persisted_or_matching_breaks_on_reload(self) -> None:
        """A taxonomy reloaded without centroids cannot classify or retain ids."""
        pool = FakePool()
        version = make_version(nodes=(make_node("n-1", "Export failures", [1.0, 0.0]),))
        await repo(pool).save(version)
        assert json.loads(pool.calls[0][2][4])[0]["centroid"] == [1.0, 0.0]

    async def test_a_version_row_round_trips_into_the_domain(self) -> None:
        node = make_node("n-1", "Export failures", [1.0, 0.0])
        pool = FakePool(
            rows=[
                [
                    {
                        "version_id": "v1",
                        "tenant_id": "acme",
                        "status": "candidate",
                        "parent_version_id": None,
                        "nodes": json.dumps([node.as_row()]),
                        "created_at": NOW,
                    }
                ]
            ]
        )
        version = await repo(pool).get_version(TENANT, VersionId("v1"))
        assert version is not None
        assert version.status is VersionStatus.CANDIDATE
        assert version.nodes[0].label == "Export failures"
        assert version.nodes[0].centroid == node.centroid
        assert version.parent_version_id is None

    async def test_a_parent_link_survives_the_round_trip(self) -> None:
        pool = FakePool(
            rows=[
                [
                    {
                        "version_id": "v2",
                        "tenant_id": "acme",
                        "status": "promoted",
                        "parent_version_id": "v1",
                        "nodes": [],
                        "created_at": NOW,
                    }
                ]
            ]
        )
        version = await repo(pool).promoted(TENANT)
        assert version is not None
        assert version.parent_version_id == VersionId("v1")

    async def test_no_promoted_version_is_none(self) -> None:
        assert await repo(FakePool()).promoted(TENANT) is None

    async def test_listing_versions_maps_every_row(self) -> None:
        row = {
            "version_id": "v1",
            "tenant_id": "acme",
            "status": "rejected",
            "parent_version_id": None,
            "nodes": None,
            "created_at": NOW,
        }
        versions = await repo(FakePool(rows=[[row, {**row, "version_id": "v2"}]])).list_versions(TENANT)
        assert [version.id.value for version in versions] == ["v1", "v2"]

    async def test_promotion_demotes_the_incumbent_first(self) -> None:
        pool = FakePool()
        await repo(pool).set_status(TENANT, VersionId("v2"), VersionStatus.PROMOTED)
        assert len(pool.calls) == 2
        assert "superseded" in pool.sql_for(0).lower() or "status" in pool.sql_for(0).lower()

    async def test_a_non_promoting_transition_is_a_single_statement(self) -> None:
        pool = FakePool()
        await repo(pool).set_status(TENANT, VersionId("v2"), VersionStatus.REJECTED)
        assert len(pool.calls) == 1


class TestAssignments:
    async def test_replace_clears_before_it_writes(self) -> None:
        pool = FakePool()
        await repo(pool).replace(
            TENANT,
            VersionId("v1"),
            [Assignment(record_id=RecordId("r-1"), node_id=NodeId("n-1"), raw_score=0.9, confidence=0.8)],
        )
        assert pool.calls[0][0] == "execute"
        assert pool.calls[1][0] == "executemany"

    async def test_replacing_with_nothing_still_clears(self) -> None:
        pool = FakePool()
        await repo(pool).replace(TENANT, VersionId("v1"), [])
        assert len(pool.calls) == 1

    async def test_assignment_rows_are_mapped_back(self) -> None:
        pool = FakePool(
            rows=[[{"record_id": "r-1", "node_id": "n-1", "raw_score": 0.9, "confidence": 0.8, "abstained": False}]]
        )
        assignments = await repo(pool).for_record(TENANT, RecordId("r-1"))
        assert assignments[0].node_id == NodeId("n-1")
        assert assignments[0].abstained is False

    async def test_top_nodes_are_returned_as_typed_pairs(self) -> None:
        pool = FakePool(rows=[[{"node_id": "n-1", "total": 12}, {"node_id": "n-2", "total": 4}]])
        assert await repo(pool).top_nodes(TENANT) == ((NodeId("n-1"), 12), (NodeId("n-2"), 4))

    async def test_the_trend_comes_back_sorted_by_bucket(self) -> None:
        pool = FakePool(rows=[[{"bucket": 3, "total": 1}, {"bucket": 1, "total": 5}]])
        assert await repo(pool).trend(TENANT, NodeId("n-1")) == ((1, 5), (3, 1))


class TestOverridesAndGolden:
    def override(self) -> Override:
        return Override(
            id="o-1",
            tenant_id=TENANT,
            kind=OverrideKind.PIN_LABEL,
            created_at=NOW,
            author="dana",
            node_ids=(NodeId("n-1"),),
            label="Export Failures",
            note="reviewed",
        )

    async def test_an_override_is_stored_as_its_own_json_document(self) -> None:
        pool = FakePool()
        await repo(pool).append(self.override())
        payload = json.loads(pool.calls[0][2][3])
        assert payload["kind"] == "pin_label"
        assert payload["label"] == "Export Failures"

    async def test_an_override_round_trips_through_json(self) -> None:
        pool = FakePool()
        await repo(pool).append(self.override())
        stored = json.loads(pool.calls[0][2][3])
        restored = await repo(FakePool(rows=[[{"payload": json.dumps(stored)}]])).list_overrides(TENANT)
        assert restored[0].kind is OverrideKind.PIN_LABEL
        assert restored[0].author == "dana"
        assert restored[0].node_ids == (NodeId("n-1"),)

    async def test_a_driver_decoded_override_payload_is_accepted(self) -> None:
        pool = FakePool()
        await repo(pool).append(self.override())
        stored = json.loads(pool.calls[0][2][3])
        restored = await repo(FakePool(rows=[[{"payload": stored}]])).list_overrides(TENANT)
        assert restored[0].id == "o-1"

    async def test_a_record_override_keeps_its_record_id(self) -> None:
        override = Override(
            id="o-2",
            tenant_id=TENANT,
            kind=OverrideKind.RELABEL_RECORD,
            created_at=NOW,
            record_id=RecordId("r-1"),
            node_ids=(NodeId("n-1"),),
        )
        pool = FakePool()
        await repo(pool).append(override)
        stored = json.loads(pool.calls[0][2][3])
        restored = await repo(FakePool(rows=[[{"payload": stored}]])).list_overrides(TENANT)
        assert restored[0].record_id == RecordId("r-1")

    async def test_registering_golden_labels_returns_the_new_total(self) -> None:
        pool = FakePool(values=[7])
        assert await repo(pool).register(TENANT, {"r-1": "n-1", "r-2": "n-2"}) == 7

    async def test_golden_labels_load_as_a_flat_mapping(self) -> None:
        pool = FakePool(rows=[[{"record_id": "r-1", "node_id": "n-1"}]])
        assert await repo(pool).load(TENANT) == {"r-1": "n-1"}


class TestReports:
    async def test_a_report_is_stored_as_json(self) -> None:
        pool = FakePool()
        await repo(pool).put(TENANT, VersionId("v1"), "quality", {"macro_f1": 0.9})
        assert json.loads(pool.calls[0][2][3]) == {"macro_f1": 0.9}

    async def test_a_stored_report_round_trips(self) -> None:
        pool = FakePool(rows=[[{"payload": json.dumps({"macro_f1": 0.9})}]])
        assert await repo(pool).get_report(TENANT, VersionId("v1"), "quality") == {"macro_f1": 0.9}

    async def test_a_driver_decoded_report_is_accepted(self) -> None:
        pool = FakePool(rows=[[{"payload": {"macro_f1": 0.5}}]])
        assert await repo(pool).get_report(TENANT, VersionId("v1"), "quality") == {"macro_f1": 0.5}

    async def test_a_missing_report_is_none(self) -> None:
        assert await repo(FakePool()).get_report(TENANT, VersionId("v1"), "quality") is None


class TestFailureTranslation:
    @pytest.mark.parametrize(
        "failure",
        [ConnectionRefusedError("no route"), TimeoutError("too slow"), RuntimeError("relation does not exist")],
    )
    async def test_every_driver_failure_becomes_one_typed_error(self, failure: Exception) -> None:
        pool = FakePool()
        pool.fail = failure
        with pytest.raises(UpstreamUnavailableError) as caught:
            await repo(pool).count(TENANT)
        assert caught.value.code == "UPSTREAM_UNAVAILABLE"
        assert caught.value.retryable is True

    async def test_the_original_error_text_is_kept_for_the_operator(self) -> None:
        pool = FakePool()
        pool.fail = RuntimeError("relation taxonomy_versions does not exist")
        with pytest.raises(UpstreamUnavailableError) as caught:
            await repo(pool).promoted(TENANT)
        assert "taxonomy_versions" in str(caught.value.details["error"])

    async def test_a_write_failure_is_translated_too(self) -> None:
        pool = FakePool()
        pool.fail = RuntimeError("read-only transaction")
        with pytest.raises(UpstreamUnavailableError):
            await repo(pool).save(make_version())


class TestShutdown:
    async def test_closing_the_repository_closes_the_pool(self) -> None:
        pool = FakePool()
        await repo(pool).aclose()
        assert pool.closed is True
