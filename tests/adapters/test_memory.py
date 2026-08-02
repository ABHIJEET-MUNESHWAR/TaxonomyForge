"""In-memory adapters: the reference implementation of every storage port."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from taxonomyforge.adapters.memory import (
    InMemoryAssignmentReadModel,
    InMemoryCache,
    InMemoryFeedbackRepository,
    InMemoryGoldenSetStore,
    InMemoryOverrideStore,
    InMemoryReportStore,
    InMemoryTaxonomyStore,
    NullCache,
)
from taxonomyforge.app.ports import FixedClock
from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.model import (
    Assignment,
    FeedbackRecord,
    NodeId,
    RecordId,
    SourceKind,
    TaxonomyNode,
    TaxonomyVersion,
    TenantId,
    Vector,
    VersionId,
    VersionStatus,
)
from taxonomyforge.domain.overrides import Override, OverrideKind

ACME, GLOBEX = TenantId("acme"), TenantId("globex")
T0 = datetime(2024, 1, 1, tzinfo=UTC)


def record(index: int, tenant: TenantId = ACME, *, days: int = 0) -> FeedbackRecord:
    return FeedbackRecord(
        id=RecordId(f"{tenant.value}:r{index}"),
        tenant_id=tenant,
        source=SourceKind.SUPPORT_TICKET,
        text=f"feedback number {index}",
        created_at=T0 + timedelta(days=days),
    )


def version(version_id: str = "v1", tenant: TenantId = ACME, status=VersionStatus.CANDIDATE) -> TaxonomyVersion:
    return TaxonomyVersion(
        id=VersionId(version_id),
        tenant_id=tenant,
        nodes=(
            TaxonomyNode(
                id=NodeId("export"),
                label="Export fails",
                centroid=Vector.of([1.0, 0.0]),
                version_id=VersionId(version_id),
            ),
        ),
        created_at=T0,
        status=status,
    )


class TestFeedbackRepository:
    async def test_records_are_stored_and_read_back(self) -> None:
        repo = InMemoryFeedbackRepository()
        assert await repo.add([record(1), record(2)]) == 2
        assert await repo.count(ACME) == 2

    async def test_duplicate_ids_are_ignored_so_retries_are_safe(self) -> None:
        # An at-least-once ingest pipeline will redeliver; the second delivery
        # must be a no-op rather than a double-counted theme.
        repo = InMemoryFeedbackRepository()
        await repo.add([record(1)])
        assert await repo.add([record(1)]) == 0
        assert await repo.count(ACME) == 1

    async def test_tenants_cannot_see_each_other(self) -> None:
        repo = InMemoryFeedbackRepository()
        await repo.add([record(1, ACME), record(1, GLOBEX)])
        assert await repo.count(ACME) == 1
        assert await repo.count(GLOBEX) == 1

    async def test_a_limit_caps_the_result(self) -> None:
        repo = InMemoryFeedbackRepository()
        await repo.add([record(index) for index in range(10)])
        assert len(await repo.list_for_tenant(ACME, limit=3)) == 3

    async def test_a_single_record_can_be_fetched_by_id(self) -> None:
        repo = InMemoryFeedbackRepository()
        await repo.add([record(1)])
        assert (await repo.get(ACME, RecordId("acme:r1"))).text == "feedback number 1"

    async def test_an_unknown_record_is_none_not_an_error(self) -> None:
        assert await InMemoryFeedbackRepository().get(ACME, RecordId("nope")) is None

    async def test_an_unknown_tenant_reads_as_empty(self) -> None:
        assert await InMemoryFeedbackRepository().list_for_tenant(TenantId("ghost")) == ()

    async def test_adding_nothing_stores_nothing(self) -> None:
        assert await InMemoryFeedbackRepository().add([]) == 0

    async def test_sharding_keeps_a_tenant_whole(self) -> None:
        # Sharding is a write-throughput device; it must never split one tenant's
        # corpus, or every read would need a scatter-gather.
        repo = InMemoryFeedbackRepository(shards=8)
        await repo.add([record(index) for index in range(20)])
        assert await repo.count(ACME) == 20


class TestTaxonomyStore:
    async def test_a_saved_version_can_be_read_back(self) -> None:
        store = InMemoryTaxonomyStore()
        await store.save(version())
        assert (await store.get(ACME, VersionId("v1"))).id == VersionId("v1")

    async def test_an_unknown_version_is_none(self) -> None:
        assert await InMemoryTaxonomyStore().get(ACME, VersionId("nope")) is None

    async def test_there_is_no_promoted_version_until_one_is_promoted(self) -> None:
        store = InMemoryTaxonomyStore()
        await store.save(version())
        assert await store.promoted(ACME) is None

    async def test_promoting_makes_a_version_current(self) -> None:
        store = InMemoryTaxonomyStore()
        await store.save(version())
        await store.set_status(ACME, VersionId("v1"), VersionStatus.PROMOTED)
        assert (await store.promoted(ACME)).id == VersionId("v1")

    async def test_promoting_a_second_version_supersedes_the_first(self) -> None:
        # Two promoted versions at once would make "the current taxonomy"
        # ambiguous, and every read would have to guess.
        store = InMemoryTaxonomyStore()
        await store.save(version("v1"))
        await store.set_status(ACME, VersionId("v1"), VersionStatus.PROMOTED)
        await store.save(version("v2"))
        await store.set_status(ACME, VersionId("v2"), VersionStatus.PROMOTED)
        assert (await store.promoted(ACME)).id == VersionId("v2")
        assert (await store.get(ACME, VersionId("v1"))).status is VersionStatus.SUPERSEDED

    async def test_versions_are_listed_newest_first(self) -> None:
        store = InMemoryTaxonomyStore()
        await store.save(version("v1"))
        await store.save(
            TaxonomyVersion(id=VersionId("v2"), tenant_id=ACME, nodes=(), created_at=T0 + timedelta(days=1))
        )
        assert [item.id.value for item in await store.list_versions(ACME)] == ["v2", "v1"]

    async def test_an_illegal_transition_is_refused(self) -> None:
        store = InMemoryTaxonomyStore()
        await store.save(version("v1", status=VersionStatus.REJECTED))
        with pytest.raises(ValidationError):
            await store.set_status(ACME, VersionId("v1"), VersionStatus.PROMOTED)

    async def test_setting_the_status_of_an_unknown_version_is_a_no_op(self) -> None:
        # Promotion is driven by events that can be redelivered after the version
        # was cleaned up; raising here would poison a partition for good.
        store = InMemoryTaxonomyStore()
        await store.set_status(ACME, VersionId("ghost"), VersionStatus.PROMOTED)
        assert await store.promoted(ACME) is None


class TestAssignmentReadModel:
    def _assignments(self, count: int = 3):
        return [
            Assignment(
                record_id=RecordId(f"r{index}"),
                node_id=NodeId("export" if index % 2 == 0 else "billing"),
                raw_score=0.9,
                confidence=0.8,
            )
            for index in range(count)
        ]

    async def test_replacing_a_projection_swaps_it_wholesale(self) -> None:
        model = InMemoryAssignmentReadModel()
        await model.replace(ACME, VersionId("v1"), self._assignments(3))
        await model.replace(ACME, VersionId("v2"), self._assignments(1))
        assert sum(count for _node, count in await model.top_nodes(ACME)) == 1

    async def test_top_nodes_are_ordered_by_volume(self) -> None:
        model = InMemoryAssignmentReadModel()
        await model.replace(ACME, VersionId("v1"), self._assignments(5))
        rows = await model.top_nodes(ACME, limit=2)
        assert rows[0][1] >= rows[1][1]

    async def test_one_record_can_be_traced_to_its_node(self) -> None:
        model = InMemoryAssignmentReadModel()
        await model.replace(ACME, VersionId("v1"), self._assignments(2))
        assert (await model.for_record(ACME, RecordId("r0")))[0].node_id == NodeId("export")

    async def test_an_unknown_record_has_no_assignments(self) -> None:
        assert await InMemoryAssignmentReadModel().for_record(ACME, RecordId("ghost")) == ()

    async def test_the_trend_is_bucketed_by_month(self) -> None:
        model = InMemoryAssignmentReadModel()
        await model.replace(ACME, VersionId("v1"), self._assignments(4))
        await model.observe_times(ACME, {f"r{index}": T0 + timedelta(days=40 * index) for index in range(4)})
        assert len(await model.trend(ACME, NodeId("export"), buckets=6)) <= 6

    async def test_a_trend_for_an_unknown_node_is_empty(self) -> None:
        assert await InMemoryAssignmentReadModel().trend(ACME, NodeId("ghost")) == ()

    async def test_tenants_have_separate_projections(self) -> None:
        model = InMemoryAssignmentReadModel()
        await model.replace(ACME, VersionId("v1"), self._assignments(3))
        assert await model.top_nodes(GLOBEX) == ()


class TestOverrideStore:
    def _override(self, seq: int = 1, tenant: TenantId = ACME) -> Override:
        return Override(
            id=f"o{seq}",
            tenant_id=tenant,
            kind=OverrideKind.BLOCK_NODE,
            created_at=T0 + timedelta(seconds=seq),
            node_ids=(NodeId("export"),),
        )

    async def test_overrides_are_appended_and_listed(self) -> None:
        store = InMemoryOverrideStore()
        await store.append(self._override(1))
        assert len(await store.list_for_tenant(ACME)) == 1

    async def test_they_come_back_in_chronological_order(self) -> None:
        # Replay is order-sensitive, so the store must not rely on insertion order.
        store = InMemoryOverrideStore()
        await store.append(self._override(9))
        await store.append(self._override(1))
        assert [item.id for item in await store.list_for_tenant(ACME)] == ["o1", "o9"]

    async def test_tenants_are_isolated(self) -> None:
        store = InMemoryOverrideStore()
        await store.append(self._override(1, GLOBEX))
        assert await store.list_for_tenant(ACME) == ()


class TestGoldenSetStore:
    async def test_labels_are_registered_and_loaded(self) -> None:
        store = InMemoryGoldenSetStore()
        assert await store.register(ACME, {"r1": "export"}) == 1
        assert await store.load(ACME) == {"r1": "export"}

    async def test_re_registering_a_record_updates_its_label(self) -> None:
        store = InMemoryGoldenSetStore()
        await store.register(ACME, {"r1": "export"})
        await store.register(ACME, {"r1": "billing"})
        assert (await store.load(ACME))["r1"] == "billing"

    async def test_an_unlabelled_tenant_loads_as_empty(self) -> None:
        assert await InMemoryGoldenSetStore().load(GLOBEX) == {}


class TestReportStore:
    async def test_a_report_round_trips(self) -> None:
        store = InMemoryReportStore()
        await store.put(ACME, VersionId("v1"), "quality", {"macro_f1": 0.9})
        assert (await store.get(ACME, VersionId("v1"), "quality"))["macro_f1"] == 0.9

    async def test_report_kinds_do_not_collide(self) -> None:
        store = InMemoryReportStore()
        await store.put(ACME, VersionId("v1"), "quality", {"a": 1})
        await store.put(ACME, VersionId("v1"), "evolution", {"b": 2})
        assert (await store.get(ACME, VersionId("v1"), "quality")) == {"a": 1}

    async def test_a_missing_report_is_none(self) -> None:
        assert await InMemoryReportStore().get(ACME, VersionId("v1"), "quality") is None


class TestCaches:
    async def test_a_value_round_trips(self) -> None:
        cache = InMemoryCache()
        await cache.set("k", "v")
        assert await cache.get("k") == "v"

    async def test_a_missing_key_is_none(self) -> None:
        assert await InMemoryCache().get("nope") is None

    async def test_an_entry_expires_once_its_ttl_passes(self) -> None:
        clock = FixedClock(T0)
        cache = InMemoryCache(clock=clock)
        await cache.set("k", "v", ttl_seconds=10)
        assert await cache.get("k") == "v"
        clock.advance(11)
        assert await cache.get("k") is None

    async def test_invalidation_is_by_prefix_so_a_tenant_can_be_cleared(self) -> None:
        cache = InMemoryCache()
        await cache.set("tf:acme:version", "a")
        await cache.set("tf:globex:version", "b")
        await cache.invalidate("tf:acme")
        assert await cache.get("tf:acme:version") is None
        assert await cache.get("tf:globex:version") == "b"

    async def test_the_null_cache_never_stores_anything(self) -> None:
        # Used when caching is disabled: it must be a working no-op, not a stub
        # that raises when someone forgets it is there.
        cache = NullCache()
        await cache.set("k", "v")
        await cache.invalidate("k")
        assert await cache.get("k") is None
