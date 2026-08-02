"""Errors, events and partitioning - the small, load-bearing modules."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest

from taxonomyforge.domain import errors, events
from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.partition import (
    PartitionPlan,
    month_key,
    month_range,
    plan_partitions,
    shard_for,
    shard_occupancy,
    skew_ratio,
)


class TestErrors:
    def test_every_error_carries_a_stable_machine_readable_code(self) -> None:
        # Clients branch on the code, so it is part of the API contract and must
        # not be derived from the class name at call time.
        assert errors.ValidationError("x").code == "VALIDATION_ERROR"
        assert errors.QualityGateFailedError("x").code == "QUALITY_GATE_FAILED"
        assert errors.UpstreamUnavailableError("x").code == "UPSTREAM_UNAVAILABLE"

    def test_codes_are_unique_across_the_hierarchy(self) -> None:
        subclasses = [
            value
            for value in vars(errors).values()
            if isinstance(value, type) and issubclass(value, errors.DomainError) and value is not errors.DomainError
        ]
        codes = [subclass("x").code for subclass in subclasses]
        assert len(codes) == len(set(codes))

    def test_retryability_distinguishes_a_bad_request_from_a_bad_moment(self) -> None:
        # A client must be able to tell "never try this again" from "try later"
        # without parsing the message.
        assert not errors.ValidationError("x").retryable
        assert errors.UpstreamUnavailableError("x").retryable

    def test_details_travel_with_the_error(self) -> None:
        payload = errors.NotEnoughDataError("too few", details={"have": 3, "need": 12}).as_dict()
        assert payload["details"] == {"have": 3, "need": 12}
        assert payload["code"] == "NOT_ENOUGH_DATA"

    def test_an_error_without_details_still_serialises(self) -> None:
        assert errors.ValidationError("bad").as_dict()["details"] == {}

    def test_every_domain_error_is_catchable_as_one_type(self) -> None:
        with pytest.raises(errors.DomainError):
            raise errors.TenantNotFoundError("nope")


class TestEvents:
    def test_the_topic_is_shared_by_every_event(self) -> None:
        event = events.feedback_ingested("acme", {"stored": 3})
        assert event.TOPIC

    def test_the_partition_key_is_the_tenant(self) -> None:
        # Per-tenant ordering is guaranteed by the partitioner, so the key must
        # be the tenant and nothing else.
        assert events.taxonomy_promoted("acme", {"version_id": "v1"}).partition_key == "acme"

    def test_an_event_round_trips_through_json(self) -> None:
        original = events.clustering_completed("acme", {"k": 4}, correlation_id="cid-1")
        restored = events.DomainEvent.from_json(original.to_json())
        assert restored.type is original.type
        assert restored.tenant_id == "acme"
        assert restored.correlation_id == "cid-1"

    def test_the_payload_survives_serialisation(self) -> None:
        restored = events.DomainEvent.from_json(events.quality_evaluated("acme", {"macro_f1": 0.9}).to_json())
        assert restored.payload["macro_f1"] == pytest.approx(0.9)

    def test_as_dict_is_json_serialisable(self) -> None:
        json.dumps(events.reasons_mined("acme", {"spans": 12}).as_dict())

    def test_every_event_type_has_a_dotted_name(self) -> None:
        assert all("." in member.value for member in events.EventType)

    @pytest.mark.parametrize(
        "factory",
        [
            events.feedback_ingested,
            events.reasons_mined,
            events.clustering_completed,
            events.labels_induced,
            events.taxonomy_proposed,
            events.evolution_computed,
            events.quality_evaluated,
            events.taxonomy_promoted,
            events.taxonomy_rejected,
            events.override_applied,
            events.assignments_projected,
        ],
    )
    def test_every_factory_produces_a_well_formed_event(self, factory) -> None:
        event = factory("acme", {"note": "x"})
        assert event.tenant_id == "acme"
        assert event.event_id
        assert event.occurred_at.tzinfo is not None

    def test_two_events_never_share_an_id(self) -> None:
        first, second = events.feedback_ingested("acme", {}), events.feedback_ingested("acme", {})
        assert first.event_id != second.event_id

    def test_a_blank_tenant_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            events.DomainEvent(type=events.EventType.FEEDBACK_INGESTED, tenant_id="")

    def test_malformed_json_is_rejected_at_the_boundary(self) -> None:
        with pytest.raises(ValidationError):
            events.DomainEvent.from_json("{not json")

    def test_an_unknown_event_type_is_rejected(self) -> None:
        # Forward compatibility is a decision, not an accident: an unrecognised
        # type is a poison pill and must be named as one.
        with pytest.raises(ValidationError):
            events.DomainEvent.from_json(json.dumps({"type": "not.a.real.event", "tenant_id": "acme"}))


class TestShardFor:
    def test_the_same_tenant_always_lands_on_the_same_shard(self) -> None:
        assert shard_for("acme", 8) == shard_for("acme", 8)

    def test_shards_are_within_range(self) -> None:
        assert all(0 <= shard_for(f"tenant-{index}", 8) < 8 for index in range(100))

    def test_a_single_shard_absorbs_everyone(self) -> None:
        assert shard_for("acme", 1) == 0

    def test_a_non_positive_shard_count_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            shard_for("acme", 0)

    def test_the_hash_spreads_tenants_reasonably_evenly(self) -> None:
        # A hash that clumps would silently recreate the hot-partition problem
        # sharding exists to solve.
        occupancy = shard_occupancy([f"tenant-{index}" for index in range(400)], 8)
        assert skew_ratio(occupancy) < 1.5


class TestMonthKeys:
    def test_a_month_key_is_year_times_100_plus_month(self) -> None:
        assert month_key(datetime(2024, 3, 15, tzinfo=UTC)) == 202403

    def test_a_plain_date_works_too(self) -> None:
        assert month_key(date(2024, 3, 15)) == 202403

    def test_a_range_within_one_month_is_a_single_key(self) -> None:
        assert month_range(date(2024, 3, 1), date(2024, 3, 31)) == (202403,)

    def test_a_range_crossing_a_year_boundary_wraps_correctly(self) -> None:
        assert month_range(date(2023, 11, 1), date(2024, 2, 1)) == (202311, 202312, 202401, 202402)

    def test_a_reversed_range_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            month_range(date(2024, 3, 1), date(2024, 1, 1))


class TestPlanPartitions:
    def test_a_plan_names_the_shard_and_every_month_it_touches(self) -> None:
        plan = plan_partitions("acme", date(2024, 1, 1), date(2024, 3, 1), shards=4)
        assert plan.shard == shard_for("acme", 4)
        assert plan.months == (202401, 202402, 202403)
        assert plan.touched == 3

    def test_a_plan_serialises(self) -> None:
        payload = plan_partitions("acme", date(2024, 1, 1), date(2024, 1, 31)).as_dict()
        assert payload["touched"] == 1

    def test_a_plan_with_no_months_touches_nothing(self) -> None:
        assert PartitionPlan(shard=0, months=()).touched == 0


class TestSkew:
    def test_a_perfectly_even_distribution_has_no_skew(self) -> None:
        assert skew_ratio({0: 10, 1: 10, 2: 10}) == pytest.approx(1.0)

    def test_a_hot_shard_shows_up_as_a_high_ratio(self) -> None:
        assert skew_ratio({0: 100, 1: 1, 2: 1}) > 2.0

    def test_an_empty_distribution_is_not_skewed(self) -> None:
        assert skew_ratio({}) == 1.0
