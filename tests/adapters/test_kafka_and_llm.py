"""Kafka publishing/consuming and the LLM HTTP client, driven by fakes.

Both modules are thin translation layers over a library, and both encode a
policy decision that is worth pinning down:

* the publisher must **never lose an event** when the broker is down - it queues
  to an outbox and reports the failure, rather than raising into a saga that has
  already committed its work;
* the consumer must **never auto-commit** - a poison pill is dropped deliberately
  while an infrastructure fault leaves the offset uncommitted for redelivery.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from taxonomyforge.adapters.agent.client import OpenAICompatibleClient
from taxonomyforge.adapters.messaging import KafkaEventPublisher, KafkaIngestConsumer, Outbox, encode_event
from taxonomyforge.domain.errors import UpstreamUnavailableError, ValidationError
from taxonomyforge.domain.events import DomainEvent, EventType
from taxonomyforge.observability.metrics import Metrics
from taxonomyforge.resilience import PolicyConfig, ResiliencePolicy, RetryPolicy


def event(index: int = 0) -> DomainEvent:
    return DomainEvent(
        type=EventType.FEEDBACK_INGESTED,
        tenant_id="acme",
        payload={"count": index},
        occurred_at=datetime(2024, 1, 1, tzinfo=UTC),
    )


def policy() -> ResiliencePolicy:
    return ResiliencePolicy(PolicyConfig(timeout_seconds=5.0, retry=RetryPolicy(max_attempts=1)))


class FakeProducer:
    def __init__(self, *, fail: Exception | None = None) -> None:
        self.sent: list[tuple[str, bytes, bytes]] = []
        self.started = False
        self.stopped = False
        self.fail = fail

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def send_and_wait(self, topic: str, value: bytes, key: bytes | None = None) -> None:
        if self.fail is not None:
            raise self.fail
        self.sent.append((topic, value, key or b""))


def publisher(producer: FakeProducer, metrics: Metrics) -> KafkaEventPublisher:
    return KafkaEventPublisher(producer, "taxonomyforge.events", policy(), metrics)


def counter(metrics: Metrics, name: str, labels: dict[str, str]) -> float:
    return metrics.registry.get_sample_value(name, labels) or 0.0


class TestOutbox:
    async def test_it_starts_empty(self) -> None:
        assert Outbox().size == 0

    async def test_drain_returns_events_in_order(self) -> None:
        outbox = Outbox()
        await outbox.append(event(1))
        await outbox.append(event(2))
        drained = await outbox.drain()
        assert [item.payload["count"] for item in drained] == [1, 2]
        assert outbox.size == 0

    async def test_drain_respects_its_limit(self) -> None:
        outbox = Outbox()
        for index in range(5):
            await outbox.append(event(index))
        assert len(await outbox.drain(limit=2)) == 2
        assert outbox.size == 3

    async def test_requeued_events_keep_their_order_at_the_front(self) -> None:
        outbox = Outbox()
        await outbox.append(event(9))
        batch = (event(1), event(2))
        await outbox.requeue(batch)
        drained = await outbox.drain()
        assert [item.payload["count"] for item in drained] == [1, 2, 9]

    async def test_draining_an_empty_outbox_is_not_an_error(self) -> None:
        assert await Outbox().drain() == ()


class TestKafkaPublisher:
    async def test_start_is_idempotent(self, metrics: Metrics) -> None:
        producer = FakeProducer()
        subject = publisher(producer, metrics)
        await subject.start()
        await subject.start()
        assert producer.started is True

    async def test_a_published_event_is_encoded_and_keyed_by_tenant(self, metrics: Metrics) -> None:
        producer = FakeProducer()
        await publisher(producer, metrics).publish(event())
        topic, value, key = producer.sent[0]
        assert topic == "taxonomyforge.events"
        assert json.loads(value)["type"] == "feedback.ingested"
        assert key == b"acme"

    async def test_success_is_counted_by_event_type(self, metrics: Metrics) -> None:
        await publisher(FakeProducer(), metrics).publish(event())
        assert (
            counter(metrics, "tf_events_published_total", {"event_type": "feedback.ingested", "outcome": "success"})
            == 1.0
        )

    async def test_only_domain_events_may_be_published(self, metrics: Metrics) -> None:
        with pytest.raises(ValidationError, match="only DomainEvent"):
            await publisher(FakeProducer(), metrics).publish({"type": "not-an-event"})

    async def test_a_broker_outage_queues_rather_than_raising(self, metrics: Metrics) -> None:
        subject = publisher(FakeProducer(fail=ConnectionError("no broker")), metrics)
        await subject.publish(event())
        assert subject._outbox.size == 1  # noqa: SLF001
        assert (
            counter(metrics, "tf_events_published_total", {"event_type": "feedback.ingested", "outcome": "error"})
            == 1.0
        )

    async def test_a_batch_is_published_event_by_event(self, metrics: Metrics) -> None:
        producer = FakeProducer()
        await publisher(producer, metrics).publish_batch([event(1), event(2)])
        assert len(producer.sent) == 2

    async def test_flushing_an_empty_outbox_is_a_no_op(self, metrics: Metrics) -> None:
        assert await publisher(FakeProducer(), metrics).flush() == 0

    async def test_flush_drains_the_outbox_once_the_broker_returns(self, metrics: Metrics) -> None:
        producer = FakeProducer(fail=ConnectionError("no broker"))
        subject = publisher(producer, metrics)
        await subject.publish(event(1))
        await subject.publish(event(2))
        producer.fail = None
        assert await subject.flush() == 2
        assert len(producer.sent) == 2

    async def test_a_failed_flush_requeues_everything_and_reports(self, metrics: Metrics) -> None:
        producer = FakeProducer(fail=ConnectionError("still down"))
        subject = publisher(producer, metrics)
        await subject.publish(event(1))
        with pytest.raises(UpstreamUnavailableError, match="kafka is unavailable"):
            await subject.flush()
        assert subject._outbox.size == 1  # noqa: SLF001

    async def test_closing_stops_a_started_producer(self, metrics: Metrics) -> None:
        producer = FakeProducer()
        subject = publisher(producer, metrics)
        await subject.start()
        await subject.aclose()
        assert producer.stopped is True

    async def test_closing_an_unstarted_producer_is_harmless(self, metrics: Metrics) -> None:
        producer = FakeProducer()
        await publisher(producer, metrics).aclose()
        assert producer.stopped is False


class FakeConsumer:
    def __init__(self, messages: list[Any] | None = None) -> None:
        self.messages = messages or []
        self.commits = 0
        self.stopped = False

    def __aiter__(self):  # noqa: ANN204
        async def generate():  # noqa: ANN202
            for message in self.messages:
                yield message

        return generate()

    async def commit(self) -> None:
        self.commits += 1

    async def stop(self) -> None:
        self.stopped = True


class Message:
    def __init__(self, value: bytes) -> None:
        self.value = value


def ingest_payload() -> bytes:
    return json.dumps({"tenant_id": "acme", "records": [{"id": "r-1", "text": "the csv export fails"}]}).encode()


class TestKafkaConsumer:
    async def test_a_good_message_is_handled_and_committed(self, metrics: Metrics) -> None:
        seen: list[dict] = []
        consumer = FakeConsumer([Message(ingest_payload())])
        await KafkaIngestConsumer(consumer, "t", _collect(seen), metrics).run()
        assert seen[0]["tenant_id"] == "acme"
        assert consumer.commits == 1

    async def test_a_poison_pill_is_dropped_and_committed(self, metrics: Metrics) -> None:
        consumer = FakeConsumer([Message(b"{not json")])
        await KafkaIngestConsumer(consumer, "t", _collect([]), metrics).run()
        assert consumer.commits == 1
        assert counter(metrics, "tf_records_rejected_total", {"reason": "poison_pill"}) == 1.0

    async def test_a_handler_failure_leaves_the_offset_uncommitted(self, metrics: Metrics) -> None:
        async def explode(_: dict) -> None:
            raise RuntimeError("database down")

        consumer = FakeConsumer([Message(ingest_payload())])
        await KafkaIngestConsumer(consumer, "t", explode, metrics).run()
        assert consumer.commits == 0
        assert counter(metrics, "tf_records_rejected_total", {"reason": "handler_error"}) == 1.0

    async def test_a_raw_payload_without_a_value_attribute_is_accepted(self, metrics: Metrics) -> None:
        seen: list[dict] = []
        consumer = FakeConsumer([ingest_payload()])
        await KafkaIngestConsumer(consumer, "t", _collect(seen), metrics).run()
        assert seen

    async def test_a_correlation_id_in_the_payload_is_bound_for_the_handler(self, metrics: Metrics) -> None:
        from taxonomyforge.observability.logging import correlation_id

        seen: list[str] = []

        async def handler(_: dict) -> None:
            seen.append(correlation_id())

        body = json.loads(ingest_payload())
        body["correlation_id"] = "trace-11"
        consumer = FakeConsumer([Message(json.dumps(body).encode())])
        await KafkaIngestConsumer(consumer, "t", handler, metrics).run()
        assert seen == ["trace-11"]

    async def test_closing_a_running_consumer_stops_it(self, metrics: Metrics) -> None:
        consumer = FakeConsumer()
        subject = KafkaIngestConsumer(consumer, "t", _collect([]), metrics)
        subject._running = True  # noqa: SLF001
        await subject.aclose()
        assert consumer.stopped is True

    async def test_closing_a_consumer_that_never_started_is_harmless(self, metrics: Metrics) -> None:
        consumer = FakeConsumer()
        await KafkaIngestConsumer(consumer, "t", _collect([]), metrics).aclose()
        assert consumer.stopped is False


def _collect(sink: list):  # noqa: ANN201
    async def handler(payload: dict) -> None:
        sink.append(payload)

    return handler


class FakeResponse:
    def __init__(self, body: dict, *, status: int = 200) -> None:
        self._body = body
        self._status = status

    def raise_for_status(self) -> None:
        if self._status >= 400:
            raise RuntimeError(f"HTTP {self._status}")

    def json(self) -> dict:
        return self._body


class FakeHttpClient:
    def __init__(self, response: Any = None, *, fail: Exception | None = None) -> None:
        self.response = response
        self.fail = fail
        self.requests: list[tuple[str, dict]] = []
        self.closed = False

    async def post(self, url: str, *, headers: dict, json: dict) -> Any:  # noqa: A002
        if self.fail is not None:
            raise self.fail
        self.requests.append((url, {"headers": headers, "json": json}))
        return self.response

    async def aclose(self) -> None:
        self.closed = True


def reply(content: str) -> FakeResponse:
    return FakeResponse({"choices": [{"message": {"content": content}}]})


class TestOpenAICompatibleClient:
    async def test_a_completion_is_returned_stripped(self) -> None:
        http = FakeHttpClient(reply("  Export Failures  "))
        client = OpenAICompatibleClient("https://api.example.com", "sk-test", "gpt-4o-mini", client=http)
        assert await client.complete("system", "user") == "Export Failures"

    async def test_the_request_targets_the_chat_completions_path(self) -> None:
        http = FakeHttpClient(reply("x"))
        client = OpenAICompatibleClient("https://api.example.com/", "sk-test", "gpt-4o-mini", client=http)
        await client.complete("system", "user")
        assert http.requests[0][0] == "https://api.example.com/chat/completions"

    async def test_the_api_key_is_sent_as_a_bearer_token(self) -> None:
        http = FakeHttpClient(reply("x"))
        client = OpenAICompatibleClient("https://api.example.com", "sk-test", "m", client=http)
        await client.complete("system", "user")
        assert http.requests[0][1]["headers"]["Authorization"] == "Bearer sk-test"

    async def test_generation_is_deterministic_by_construction(self) -> None:
        """Temperature zero: a label that changes between identical retrains is churn."""
        http = FakeHttpClient(reply("x"))
        client = OpenAICompatibleClient("https://api.example.com", "sk-test", "m", client=http)
        await client.complete("system", "user", max_tokens=64)
        body = http.requests[0][1]["json"]
        assert body["temperature"] == 0.0
        assert body["max_tokens"] == 64
        assert body["messages"] == [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "user"},
        ]

    @pytest.mark.parametrize(
        "response",
        [FakeResponse({}, status=500), FakeResponse({"choices": []}), FakeResponse({"choices": [{}]})],
    )
    async def test_every_bad_reply_becomes_one_typed_error(self, response: FakeResponse) -> None:
        http = FakeHttpClient(response)
        client = OpenAICompatibleClient("https://api.example.com", "sk-test", "m", client=http)
        with pytest.raises(UpstreamUnavailableError, match="llm request failed"):
            await client.complete("system", "user")

    async def test_a_transport_failure_becomes_a_typed_error(self) -> None:
        http = FakeHttpClient(fail=ConnectionError("dns failure"))
        client = OpenAICompatibleClient("https://api.example.com", "sk-test", "m", client=http)
        with pytest.raises(UpstreamUnavailableError) as caught:
            await client.complete("system", "user")
        assert "dns failure" in str(caught.value.details["error"])

    async def test_closing_closes_the_injected_client(self) -> None:
        http = FakeHttpClient(reply("x"))
        client = OpenAICompatibleClient("https://api.example.com", "sk-test", "m", client=http)
        await client.aclose()
        assert http.closed is True

    async def test_closing_before_any_request_is_harmless(self) -> None:
        await OpenAICompatibleClient("https://api.example.com", "sk-test", "m").aclose()


class TestEncoding:
    def test_an_encoded_event_is_json_bytes(self) -> None:
        payload = json.loads(encode_event(event()))
        assert payload["tenant_id"] == "acme"
        assert payload["type"] == "feedback.ingested"
