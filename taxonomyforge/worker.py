"""The background worker: ingest from Kafka, retrain on a schedule.

Two loops, both optional, both independently degradable.

**Ingest loop.** Consumes feedback batches from Kafka and sends them through the
same mediator the API uses. Not a second code path - the worker is a second
*transport* onto one application.

**Retrain loop.** Periodically re-induces the taxonomy for every active tenant.
This is where the incremental-evolution machinery earns its keep: a retrain is a
routine background job precisely because IDs survive it, so dashboards, alerts
and saved views do not break when it runs at 3am.

A retrain failure for one tenant is logged and skipped, never propagated - one
tenant with pathological data must not stop every other tenant's retrain. And the
loop always sleeps on a cancellable `wait_for`, so SIGTERM stops the worker in
milliseconds rather than at the end of a one-hour interval.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
from collections.abc import Sequence

from .app.messages import FeedbackInput, InduceTaxonomy, IngestFeedback
from .container import Container, build_container
from .domain.errors import DomainError
from .observability.logging import get_logger

_log = get_logger(__name__)

DEFAULT_RETRAIN_INTERVAL = 3600.0


class Worker:
    """Owns the loops and the shutdown handshake."""

    __slots__ = ("_consumer", "_container", "_interval", "_stop", "_tenants")

    def __init__(
        self,
        container: Container,
        *,
        tenants: Sequence[str] = (),
        interval_seconds: float = DEFAULT_RETRAIN_INTERVAL,
    ) -> None:
        self._container = container
        self._tenants = tuple(tenants)
        self._interval = max(1.0, interval_seconds)
        self._stop = asyncio.Event()
        self._consumer = None

    def request_stop(self) -> None:
        self._stop.set()

    async def handle_ingest(self, payload: dict) -> None:
        """Turn one decoded Kafka payload into an `IngestFeedback` command."""
        records = tuple(
            FeedbackInput(
                external_id=str(item.get("external_id") or item.get("id") or ""),
                text=str(item.get("text", "")),
                source=str(item.get("source", "support_ticket")),
                language=str(item.get("language", "en")),
            )
            for item in payload["records"]
        )
        await self._container.mediator.send(IngestFeedback(tenant_id=payload["tenant_id"], records=records))

    async def retrain_once(self) -> dict[str, str]:
        """One pass over every configured tenant. Failures are isolated."""
        outcomes: dict[str, str] = {}
        for tenant in self._tenants:
            try:
                result = await self._container.mediator.send(InduceTaxonomy(tenant_id=tenant, auto_promote=True))
                outcomes[tenant] = str(result["version_id"])
                _log.info("retrained tenant", extra={"tenant": tenant, "nodes": result["nodes"]})
            except DomainError as exc:
                # Expected and common: a quiet tenant has too little feedback, or
                # the quality gate refused the candidate. Neither is an incident.
                outcomes[tenant] = exc.code
                _log.info("retrain skipped", extra={"tenant": tenant, "code": exc.code})
            except Exception as exc:  # noqa: BLE001
                outcomes[tenant] = "ERROR"
                _log.error("retrain failed", extra={"tenant": tenant, "error": str(exc)})
        return outcomes

    async def retrain_loop(self) -> None:
        while not self._stop.is_set():
            await self.retrain_once()
            with contextlib.suppress(asyncio.TimeoutError):
                # Sleeping on the stop event (rather than `asyncio.sleep`) is what
                # makes shutdown immediate instead of one interval late.
                await asyncio.wait_for(self._stop.wait(), timeout=self._interval)

    async def ingest_loop(self) -> None:
        if not self._container.settings.use_kafka:
            _log.info("kafka not configured; ingest loop disabled")
            return
        try:
            from .adapters.messaging import KafkaIngestConsumer  # noqa: PLC0415

            self._consumer = await KafkaIngestConsumer.create(
                self._container.settings, self.handle_ingest, self._container.metrics
            )
        except Exception as exc:  # noqa: BLE001 - the retrain loop still has value
            _log.warning("ingest consumer unavailable", extra={"error": str(exc)})
            return
        try:
            await self._consumer.run()
        finally:
            await self._consumer.aclose()

    async def run(self) -> None:
        tasks = [asyncio.create_task(self.retrain_loop()), asyncio.create_task(self.ingest_loop())]
        try:
            await self._stop.wait()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self._consumer is not None:
                await self._consumer.aclose()
            await self._container.aclose()
            _log.info("worker stopped")


async def main(  # pragma: no cover - process entrypoint
    tenants: Sequence[str] = (), interval_seconds: float = DEFAULT_RETRAIN_INTERVAL
) -> None:
    container = build_container()
    worker = Worker(container, tenants=tenants, interval_seconds=interval_seconds)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, worker.request_stop)
    await worker.run()


if __name__ == "__main__":  # pragma: no cover
    import os

    asyncio.run(
        main(
            tuple(filter(None, os.getenv("TF_RETRAIN_TENANTS", "").split(","))),
            float(os.getenv("TF_RETRAIN_INTERVAL_SECONDS", "") or DEFAULT_RETRAIN_INTERVAL),
        )
    )


__all__ = ["DEFAULT_RETRAIN_INTERVAL", "Worker", "main"]
