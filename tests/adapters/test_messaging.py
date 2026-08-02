"""Messaging: encoding, the in-process bus, the outbox and the consumer.

The consumer tests matter most. They pin down the one decision that separates a
pipeline that loses data from one that wedges: *which failures get committed.*
"""

from __future__ import annotations

import json

import pytest

from taxonomyforge.adapters.messaging import (
    InMemoryEventPublisher,
    KafkaIngestConsumer,
    Outbox,
    decode_event,
    decode_ingest,
    encode_event,
)
from taxonomyforge.domain import events
from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.observability.metrics import new_metrics


def event(tenant: str = "acme"):
    return events.feedback_ingested(tenant, {"stored": 3})


class Message:
    """The shape aiokafka hands to a consumer callback."""

    def __init__(self, value: bytes) -> None:
        self.value = value


class FakeConsumer:
    """Records commits so a test can assert on offset behaviour."""

    def __init__(self) -> None:
        self.commits = 0
        self.stopped = False

    async def commit(self) -> None:
        self.commits += 1

    async def stop(self) -> None:
        self.stopped = True


class TestEncoding:
    def test_an_event_round_trips_through_bytes(self) -> None:
        original = event()
        assert decode_event(encode_event(original)).event_id == original.event_id

    def test_a_dict_can_be_decoded_directly(self) -> None:
        assert decode_event(event().as_dict()).tenant_id == "acme"

    def test_malformed_bytes_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            decode_event(b"\xff\xfe not json")

    def test_a_valid_ingest_payload_is_accepted(self) -> None:
        payload = decode_ingest(json.dumps({"tenant_id": "acme", "records": [{"text": "hi"}]}))
        assert payload["tenant_id"] == "acme"

    def test_bytes_and_dicts_are_both_accepted(self) -> None:
        body = {"tenant_id": "acme", "records": [{"text": "hi"}]}
        assert decode_ingest(json.dumps(body).encode()) == decode_ingest(body)

    @pytest.mark.parametrize(
        "payload",
        [
            "not json at all",
            json.dumps([1, 2, 3]),
            json.dumps({"records": [{"text": "hi"}]}),
            json.dumps({"tenant_id": "acme"}),
            json.dumps({"tenant_id": "acme", "records": []}),
            json.dumps({"tenant_id": "   ", "records": [{"text": "hi"}]}),
        ],
    )
    def test_every_malformed_ingest_payload_is_rejected(self, payload: str) -> None:
        # Strict at the boundary: a message we cannot understand is never guessed
        # at, because a guessed tenant id would write another tenant's data.
        with pytest.raises(ValidationError):
            decode_ingest(payload)

    def test_a_correlation_id_is_carried_through(self) -> None:
        payload = decode_ingest(
            json.dumps({"tenant_id": "acme", "records": [{"text": "hi"}], "correlation_id": "cid-1"})
        )
        assert payload["correlation_id"] == "cid-1"


class TestInMemoryEventPublisher:
    async def test_published_events_are_observable(self) -> None:
        publisher = InMemoryEventPublisher()
        await publisher.publish(event())
        assert len(publisher.events) == 1

    async def test_a_batch_publishes_every_event(self) -> None:
        publisher = InMemoryEventPublisher()
        await publisher.publish_batch([event(), event()])
        assert len(publisher.events) == 2

    async def test_the_buffer_is_bounded(self) -> None:
        # An unbounded "in-memory publisher" is a memory leak with a nice name.
        publisher = InMemoryEventPublisher(maxlen=3)
        await publisher.publish_batch([event() for _ in range(10)])
        assert len(publisher.events) == 3

    async def test_only_domain_events_can_be_published(self) -> None:
        with pytest.raises(ValidationError):
            await InMemoryEventPublisher().publish({"not": "an event"})

    async def test_subscribers_are_notified(self) -> None:
        publisher = InMemoryEventPublisher()
        seen = []
        publisher.subscribe(lambda item: _record(seen, item))
        await publisher.publish(event())
        assert len(seen) == 1

    async def test_a_failing_subscriber_cannot_fail_the_publish(self) -> None:
        # A downstream projection must never be able to reject a command that has
        # already succeeded.
        publisher = InMemoryEventPublisher()
        publisher.subscribe(_explode)
        await publisher.publish(event())
        assert len(publisher.events) == 1

    async def test_metrics_are_recorded(self) -> None:
        metrics = new_metrics()
        await InMemoryEventPublisher(metrics=metrics).publish(event())
        assert b"events_published_total" in metrics.export()

    async def test_the_buffer_can_be_cleared(self) -> None:
        publisher = InMemoryEventPublisher()
        await publisher.publish(event())
        publisher.clear()
        assert publisher.events == ()

    async def test_closing_is_safe(self) -> None:
        await InMemoryEventPublisher().aclose()


class TestOutbox:
    async def test_events_are_buffered_and_drained(self) -> None:
        outbox = Outbox()
        await outbox.append(event())
        assert len(await outbox.drain()) == 1
        assert outbox.size == 0

    async def test_draining_respects_the_limit(self) -> None:
        outbox = Outbox()
        for _ in range(5):
            await outbox.append(event())
        assert len(await outbox.drain(limit=2)) == 2
        assert outbox.size == 3

    async def test_requeued_events_go_back_to_the_front(self) -> None:
        # Order matters: a failed flush must not reorder a tenant's event stream.
        outbox = Outbox()
        first, second = event("a"), event("b")
        await outbox.append(first)
        await outbox.append(second)
        drained = await outbox.drain(limit=1)
        await outbox.requeue(drained)
        assert (await outbox.drain(limit=1))[0].event_id == first.event_id

    async def test_draining_an_empty_outbox_yields_nothing(self) -> None:
        assert await Outbox().drain() == ()


class TestKafkaIngestConsumer:
    def _consumer(self, handler) -> tuple[KafkaIngestConsumer, FakeConsumer]:
        fake = FakeConsumer()
        return KafkaIngestConsumer(fake, "ingest", handler, new_metrics()), fake

    async def test_a_good_message_is_handled_and_committed(self) -> None:
        seen = []
        consumer, fake = self._consumer(lambda payload: _record(seen, payload))
        await consumer._handle(Message(json.dumps({"tenant_id": "acme", "records": [{"text": "hi"}]}).encode()))
        assert len(seen) == 1
        assert fake.commits == 1

    async def test_a_poison_pill_is_dropped_and_committed(self) -> None:
        # It will never parse. Retrying it forever blocks the partition, which is
        # strictly worse than dropping one bad message loudly.
        consumer, fake = self._consumer(lambda _payload: _noop())
        await consumer._handle(Message(b"{not json"))
        assert fake.commits == 1

    async def test_an_infrastructure_failure_is_not_committed(self) -> None:
        # The message is fine; the database is not. Leaving the offset alone is
        # what makes redelivery recover the record instead of losing it.
        consumer, fake = self._consumer(lambda _payload: _explode(None))
        await consumer._handle(Message(json.dumps({"tenant_id": "acme", "records": [{"text": "hi"}]}).encode()))
        assert fake.commits == 0

    async def test_closing_stops_the_underlying_consumer(self) -> None:
        consumer, fake = self._consumer(lambda _payload: _noop())
        consumer._running = True
        await consumer.aclose()
        assert fake.stopped


async def _record(sink: list, item: object) -> None:
    sink.append(item)


async def _noop(*_args: object) -> None:
    return None


async def _explode(*_args: object) -> None:
    raise RuntimeError("subscriber blew up")
