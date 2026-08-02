"""The background worker.

The worker is a second *transport*, not a second implementation - it turns Kafka
payloads and a timer into the same commands the API sends. So the tests care
about exactly three things: the translation is faithful, one bad tenant cannot
stop the rest, and shutdown is immediate rather than one retrain interval late.
"""

from __future__ import annotations

import asyncio

import pytest

from taxonomyforge.app.messages import IngestFeedback
from taxonomyforge.config.settings import Settings
from taxonomyforge.container import Container, build_container
from taxonomyforge.worker import DEFAULT_RETRAIN_INTERVAL, Worker

from .conftest import THEMES


@pytest.fixture
def container() -> Container:
    return build_container(Settings())


class _SpyMediator:
    """Records every message on its way to the real mediator.

    The `Mediator` is a slotted object, so it cannot be monkeypatched; wrapping
    it is both possible and a better test - the worker only ever sees the port.
    """

    def __init__(self, inner, *, fail_for: str = "") -> None:
        self.inner = inner
        self.sent: list[object] = []
        self._fail_for = fail_for

    async def send(self, message):
        self.sent.append(message)
        if self._fail_for and getattr(message, "tenant_id", "") == self._fail_for:
            raise RuntimeError("shard offline")
        return await self.inner.send(message)


def spied(container: Container, *, fail_for: str = "") -> tuple[Container, _SpyMediator]:
    spy = _SpyMediator(container.mediator, fail_for=fail_for)
    wrapped = Container(
        settings=container.settings,
        metrics=container.metrics,
        mediator=spy,
        commands=container.commands,
        queries=container.queries,
        publisher=container.publisher,
    )
    return wrapped, spy


def payload(tenant: str = "acme", count: int = 12) -> dict:
    texts = [text for theme in ("export", "billing") for text in THEMES[theme]]
    return {
        "tenant_id": tenant,
        "records": [{"id": f"w-{index}", "text": texts[index]} for index in range(count)],
    }


class TestIngestTranslation:
    async def test_a_kafka_payload_becomes_an_ingest_command(self, container) -> None:
        wrapped, spy = spied(container)
        await Worker(wrapped).handle_ingest(payload())
        assert isinstance(spy.sent[0], IngestFeedback)
        assert spy.sent[0].tenant_id == "acme"
        assert len(spy.sent[0].records) == 12

    async def test_either_id_key_is_accepted(self, container) -> None:
        wrapped, spy = spied(container)
        worker = Worker(wrapped)
        await worker.handle_ingest(
            {"tenant_id": "acme", "records": [{"external_id": "a", "text": "the csv export fails"}]}
        )
        await worker.handle_ingest({"tenant_id": "acme", "records": [{"id": "b", "text": "billing charged twice"}]})
        assert [message.records[0].external_id for message in spy.sent] == ["a", "b"]

    async def test_source_and_language_default_when_absent(self, container) -> None:
        wrapped, spy = spied(container)
        await Worker(wrapped).handle_ingest({"tenant_id": "acme", "records": [{"id": "a", "text": "x y z"}]})
        record = spy.sent[0].records[0]
        assert record.source == "support_ticket"
        assert record.language == "en"

    async def test_a_malformed_payload_surfaces_rather_than_being_swallowed(self, container) -> None:
        with pytest.raises(KeyError):
            await Worker(container).handle_ingest({"tenant_id": "acme"})


class TestRetrain:
    async def test_a_tenant_with_data_is_retrained(self, container) -> None:
        await Worker(container).handle_ingest(payload())
        outcomes = await Worker(container, tenants=("acme",)).retrain_once()
        assert outcomes["acme"].startswith("acme-v")

    async def test_a_quiet_tenant_is_skipped_with_its_domain_code(self, container) -> None:
        outcomes = await Worker(container, tenants=("quiet",)).retrain_once()
        assert outcomes == {"quiet": "NOT_ENOUGH_DATA"}

    async def test_one_bad_tenant_never_stops_the_others(self, container) -> None:
        await Worker(container).handle_ingest(payload("healthy"))
        wrapped, _ = spied(container, fail_for="broken")
        outcomes = await Worker(wrapped, tenants=("broken", "healthy")).retrain_once()
        assert outcomes["broken"] == "ERROR"
        assert outcomes["healthy"].startswith("healthy-v")

    async def test_no_configured_tenants_is_a_no_op(self, container) -> None:
        assert await Worker(container).retrain_once() == {}


class TestLoops:
    async def test_the_retrain_loop_stops_immediately_on_request(self, container) -> None:
        worker = Worker(container, tenants=("quiet",), interval_seconds=3600.0)
        task = asyncio.create_task(worker.retrain_loop())
        await asyncio.sleep(0)
        worker.request_stop()
        await asyncio.wait_for(task, timeout=1.0)

    async def test_the_interval_is_floored_so_the_loop_cannot_spin(self, container) -> None:
        worker = Worker(container, interval_seconds=0.0)
        assert worker._interval == 1.0  # noqa: SLF001

    async def test_the_ingest_loop_is_disabled_without_kafka(self, container) -> None:
        await asyncio.wait_for(Worker(container).ingest_loop(), timeout=1.0)

    async def test_an_unreachable_broker_disables_ingest_rather_than_crashing(self) -> None:
        container = build_container(Settings(kafka_brokers="127.0.0.1:1"))
        await asyncio.wait_for(Worker(container).ingest_loop(), timeout=10.0)

    async def test_run_shuts_both_loops_down_and_closes_the_container(self, container) -> None:
        closed: list[str] = []

        async def close() -> None:
            closed.append("closed")

        container._closers.append(close)  # noqa: SLF001
        worker = Worker(container, tenants=("quiet",), interval_seconds=3600.0)
        task = asyncio.create_task(worker.run())
        await asyncio.sleep(0)
        worker.request_stop()
        await asyncio.wait_for(task, timeout=5.0)
        assert closed == ["closed"]


class TestDefaults:
    def test_the_default_interval_is_hourly(self) -> None:
        assert DEFAULT_RETRAIN_INTERVAL == 3600.0
