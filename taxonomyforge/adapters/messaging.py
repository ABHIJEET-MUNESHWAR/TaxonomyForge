"""Event publishing and ingest consumption.

Two publishers and one consumer, all behind the same `EventPublisher` port.

`InMemoryEventPublisher` keeps a bounded ring of events. Bounded, because an
"in-memory publisher" that grows forever is a memory leak with a nice name, and
in single-node deployments it runs for months.

`KafkaEventPublisher` imports `aiokafka` lazily so the package is importable -
and the whole test suite runs - without the broker library installed. Every
publish goes through the resilience policy, and events are keyed by tenant so
per-tenant ordering is guaranteed by the partitioner.

`KafkaIngestConsumer` makes the distinction that matters for at-least-once
delivery: a **poison pill** (a message that will never parse) is logged, counted
and committed, because retrying it forever blocks the partition; an
**infrastructure fault** is not committed, because the message is fine and will
succeed on redelivery. Conflating the two either loses data or wedges the
consumer, and which one you get is decided right here.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from ..config.settings import Settings
from ..domain.errors import UpstreamUnavailableError, ValidationError
from ..domain.events import DomainEvent
from ..observability.logging import correlation_scope, get_logger
from ..observability.metrics import Metrics
from ..resilience import ResiliencePolicy

_log = get_logger(__name__)

DEFAULT_BUFFER = 1_000


def encode_event(event: DomainEvent) -> bytes:
    return event.to_json().encode("utf-8")


def decode_event(payload: bytes | str | dict) -> DomainEvent:
    """Strict decoding at the boundary. A malformed event is never guessed at."""
    if isinstance(payload, dict):
        return DomainEvent.from_json(json.dumps(payload))
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8", errors="replace")
    return DomainEvent.from_json(payload)


def decode_ingest(payload: bytes | str | dict) -> dict:
    """Decode an inbound feedback message, rejecting anything unusable."""
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8", errors="replace")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValidationError("ingest payload is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ValidationError("ingest payload must be a JSON object")
    tenant_id = payload.get("tenant_id")
    records = payload.get("records")
    if not isinstance(tenant_id, str) or not tenant_id.strip():
        raise ValidationError("ingest payload needs a tenant_id")
    if not isinstance(records, list) or not records:
        raise ValidationError("ingest payload needs a non-empty records array")
    return {"tenant_id": tenant_id, "records": records, "correlation_id": payload.get("correlation_id")}


class InMemoryEventPublisher:
    """A bounded in-process bus. Also the assertion surface for tests."""

    __slots__ = ("_events", "_lock", "_metrics", "_subscribers")

    def __init__(self, maxlen: int = DEFAULT_BUFFER, metrics: Metrics | None = None) -> None:
        self._events: deque[DomainEvent] = deque(maxlen=maxlen)
        self._subscribers: list[Callable[[DomainEvent], Awaitable[None]]] = []
        self._lock = asyncio.Lock()
        self._metrics = metrics

    @property
    def events(self) -> tuple[DomainEvent, ...]:
        return tuple(self._events)

    def subscribe(self, handler: Callable[[DomainEvent], Awaitable[None]]) -> None:
        self._subscribers.append(handler)

    async def publish(self, event: object) -> None:
        if not isinstance(event, DomainEvent):
            raise ValidationError("only DomainEvent instances can be published")
        async with self._lock:
            self._events.append(event)
        if self._metrics is not None:
            self._metrics.events_published.labels(event_type=event.type.value, outcome="success").inc()
        for handler in self._subscribers:
            # A subscriber must never be able to fail a publish; that would make
            # a downstream projection able to reject a completed command.
            try:
                await handler(event)
            except Exception as exc:  # noqa: BLE001
                _log.warning("subscriber failed", extra={"error": str(exc), "event": event.type.value})

    async def publish_batch(self, events: Sequence[object]) -> None:
        for event in events:
            await self.publish(event)

    def clear(self) -> None:
        self._events.clear()

    async def aclose(self) -> None:
        return None


class Outbox:
    """A transactional-outbox buffer for the periods a broker is unreachable.

    Events are appended here first and drained by `flush`. If the broker is down
    the events stay queued instead of being silently dropped, and the command
    that produced them still succeeds - the alternative is failing a completed
    write because a downstream consumer's infrastructure is unhealthy.
    """

    __slots__ = ("_lock", "_pending")

    def __init__(self) -> None:
        self._pending: deque[DomainEvent] = deque()
        self._lock = asyncio.Lock()

    @property
    def size(self) -> int:
        return len(self._pending)

    async def append(self, event: DomainEvent) -> None:
        async with self._lock:
            self._pending.append(event)

    async def drain(self, limit: int = 100) -> tuple[DomainEvent, ...]:
        async with self._lock:
            batch = [self._pending.popleft() for _ in range(min(limit, len(self._pending)))]
        return tuple(batch)

    async def requeue(self, events: Sequence[DomainEvent]) -> None:
        async with self._lock:
            self._pending.extendleft(reversed(events))


class KafkaEventPublisher:
    """aiokafka publisher, guarded by the resilience policy and an outbox."""

    __slots__ = ("_metrics", "_outbox", "_policy", "_producer", "_started", "_topic")

    def __init__(self, producer: Any, topic: str, policy: ResiliencePolicy, metrics: Metrics) -> None:
        self._producer = producer
        self._topic = topic
        self._policy = policy
        self._metrics = metrics
        self._outbox = Outbox()
        self._started = False

    @classmethod
    async def create(cls, settings: Settings, metrics: Metrics) -> KafkaEventPublisher:
        from aiokafka import AIOKafkaProducer  # noqa: PLC0415

        producer = AIOKafkaProducer(
            bootstrap_servers=settings.kafka_brokers,
            enable_idempotence=True,
            acks="all",
        )
        publisher = cls(
            producer=producer,
            topic=settings.kafka_topic,
            policy=ResiliencePolicy(settings.resilience.to_policy_config()),
            metrics=metrics,
        )
        await publisher.start()
        return publisher

    async def start(self) -> None:
        if not self._started:
            await self._producer.start()
            self._started = True

    async def publish(self, event: object) -> None:
        if not isinstance(event, DomainEvent):
            raise ValidationError("only DomainEvent instances can be published")
        try:
            await self._policy.execute(lambda: self._send(event))
            self._metrics.events_published.labels(event_type=event.type.value, outcome="success").inc()
        except Exception as exc:
            self._metrics.events_published.labels(event_type=event.type.value, outcome="error").inc()
            await self._outbox.append(event)
            _log.warning("event queued to outbox", extra={"error": str(exc), "pending": self._outbox.size})

    async def _send(self, event: DomainEvent) -> None:
        await self._producer.send_and_wait(self._topic, encode_event(event), key=event.partition_key.encode("utf-8"))

    async def publish_batch(self, events: Sequence[object]) -> None:
        for event in events:
            await self.publish(event)

    async def flush(self, limit: int = 100) -> int:
        """Drain the outbox. Called by the worker on a timer."""
        batch = await self._outbox.drain(limit)
        if not batch:
            return 0
        try:
            for event in batch:
                await self._policy.execute(lambda captured=event: self._send(captured))
        except Exception as exc:
            await self._outbox.requeue(batch)
            raise UpstreamUnavailableError("kafka is unavailable", details={"error": str(exc)}) from exc
        return len(batch)

    async def aclose(self) -> None:
        if self._started:
            await self._producer.stop()
            self._started = False


class KafkaIngestConsumer:
    """Consumes feedback batches and hands them to a callback.

    Manual commits only. Auto-commit would acknowledge a message before the
    handler ran, turning any crash into silent data loss.
    """

    __slots__ = ("_consumer", "_handler", "_metrics", "_running", "_topic")

    def __init__(
        self,
        consumer: Any,
        topic: str,
        handler: Callable[[dict], Awaitable[None]],
        metrics: Metrics,
    ) -> None:
        self._consumer = consumer
        self._topic = topic
        self._handler = handler
        self._metrics = metrics
        self._running = False

    @classmethod
    async def create(
        cls, settings: Settings, handler: Callable[[dict], Awaitable[None]], metrics: Metrics
    ) -> KafkaIngestConsumer:
        from aiokafka import AIOKafkaConsumer  # noqa: PLC0415

        consumer = AIOKafkaConsumer(
            settings.kafka_ingest_topic,
            bootstrap_servers=settings.kafka_brokers,
            group_id=settings.kafka_group_id,
            enable_auto_commit=False,
            auto_offset_reset="earliest",
        )
        instance = cls(consumer, settings.kafka_ingest_topic, handler, metrics)
        await consumer.start()
        instance._running = True
        return instance

    async def run(self) -> None:
        async for message in self._consumer:
            await self._handle(message)

    async def _handle(self, message: Any) -> None:
        try:
            payload = decode_ingest(getattr(message, "value", message))
        except ValidationError as exc:
            # Poison pill: it will never parse. Count it, commit it, move on -
            # blocking the partition forever is strictly worse than dropping it.
            self._metrics.records_rejected.labels(reason="poison_pill").inc()
            _log.error("dropping unparseable ingest message", extra={"error": str(exc)})
            await self._commit()
            return
        try:
            with correlation_scope(payload.get("correlation_id")):
                await self._handler(payload)
        except Exception as exc:  # noqa: BLE001
            # Infrastructure fault: the message is fine. Do NOT commit, so it is
            # redelivered once the dependency recovers.
            self._metrics.records_rejected.labels(reason="handler_error").inc()
            _log.error("ingest handler failed; offset not committed", extra={"error": str(exc)})
            return
        await self._commit()

    async def _commit(self) -> None:
        commit = getattr(self._consumer, "commit", None)
        if commit is not None:
            await commit()

    async def aclose(self) -> None:
        if self._running:
            await self._consumer.stop()
            self._running = False


__all__ = [
    "InMemoryEventPublisher",
    "KafkaEventPublisher",
    "KafkaIngestConsumer",
    "Outbox",
    "decode_event",
    "decode_ingest",
    "encode_event",
]
