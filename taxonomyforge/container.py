"""The composition root: the only file that knows which adapters exist.

Wiring lives in exactly one place so that every other module can be read without
asking "but what is actually behind this port". It also means the degradation
policy is stated once, in one readable list:

    no TF_DATABASE_URL -> in-memory storage
    no TF_KAFKA_BROKERS -> in-process event bus
    no TF_REDIS_URL     -> in-process TTL cache
    no TF_LLM_API_KEY   -> deterministic labeller and heuristic judge

Every fallback is a `try/except ImportError` around a lazy import plus a warning
log. An optional dependency that is configured but not installed degrades the
service; it never prevents it from starting. A service that refuses to boot
because its *cache* library is missing is a worse outage than a slow one.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from .adapters.agent.judge import HeuristicJudge
from .adapters.agent.labeler import DeterministicLabeler
from .adapters.memory import (
    InMemoryAssignmentReadModel,
    InMemoryCache,
    InMemoryFeedbackRepository,
    InMemoryGoldenSetStore,
    InMemoryOverrideStore,
    InMemoryReportStore,
    InMemoryTaxonomyStore,
)
from .adapters.messaging import InMemoryEventPublisher
from .app.messages import FeedbackInput, InduceTaxonomy, IngestFeedback, Mediator
from .app.ports import SystemClock
from .app.service import TaxonomyCommandService, TaxonomyQueryService, build_mediator
from .config.settings import Settings, load_settings
from .domain.embedding import HashingEmbedder
from .observability.logging import configure_logging, get_logger
from .observability.metrics import Metrics, new_metrics
from .observability.tracing import configure_tracing
from .resilience import ResiliencePolicy

_log = get_logger(__name__)

DEMO_TENANT = "demo"


@dataclass(slots=True)
class Container:
    """Everything one process needs, already wired."""

    settings: Settings
    metrics: Metrics
    mediator: Mediator
    commands: TaxonomyCommandService
    queries: TaxonomyQueryService
    publisher: object
    tracing_enabled: bool = False
    _closers: list[Callable[[], Awaitable[None]]] = field(default_factory=list, repr=False)

    def describe(self) -> dict[str, object]:
        return {
            **self.settings.describe(),
            "tracing_enabled": self.tracing_enabled,
            "handlers": len(self.mediator.registered()),
        }

    async def bootstrap_demo(self) -> dict[str, object]:
        """Seed one tenant with enough feedback to induce a real taxonomy.

        Existing purely so `docker compose up` gives a reviewer something to
        query in the GraphQL playground within seconds, with no fixtures and no
        seed script to run separately.
        """
        base = datetime.now(UTC) - timedelta(days=60)
        templates = (
            ("the csv export fails for large reports", "support_ticket"),
            ("exporting a report to csv times out", "support_ticket"),
            ("billing charged my card twice this month", "chat"),
            ("i was double charged on my invoice", "chat"),
            ("the mobile app crashes when i log in", "review"),
            ("app crashes on login every time", "review"),
            ("search returns no results for valid queries", "survey"),
            ("cannot find anything with the search box", "survey"),
        )
        records = tuple(
            FeedbackInput(
                external_id=f"demo-{index}",
                text=f"{text} (case {index // len(templates) + 1})",
                source=source,
                created_at=base + timedelta(days=index),
            )
            for index in range(len(templates) * 5)
            for text, source in (templates[index % len(templates)],)
        )
        ingest = await self.mediator.send(IngestFeedback(tenant_id=DEMO_TENANT, records=records))
        induction = await self.mediator.send(InduceTaxonomy(tenant_id=DEMO_TENANT, k_min=2, k_max=6, auto_promote=True))
        _log.info("demo tenant bootstrapped", extra={"nodes": induction.get("nodes")})
        return {"ingest": ingest, "induction": induction}

    async def aclose(self) -> None:
        """Close in reverse construction order, and never let one failure stop the rest."""
        for close in reversed(self._closers):
            try:
                await close()
            except Exception as exc:  # noqa: BLE001 - shutdown is best-effort
                _log.warning("shutdown step failed", extra={"error": str(exc)})
        self._closers.clear()


def build_container(settings: Settings | None = None) -> Container:
    """Construct the whole object graph. Synchronous and side-effect-light."""
    resolved = settings or load_settings()
    configure_logging(resolved.log_level, json_output=resolved.log_json, service_name=resolved.service_name)
    tracing = configure_tracing(resolved.service_name, resolved.otlp_endpoint)
    metrics = new_metrics()
    closers: list[Callable[[], Awaitable[None]]] = []

    repository, store, read_model, overrides, golden, reports = _build_storage(resolved, closers)
    publisher = _build_publisher(resolved, metrics, closers)
    cache = _build_cache(resolved, metrics, closers)
    labeler, judge = _build_agent(resolved, metrics, closers)

    embedder = HashingEmbedder(dim=resolved.induction.embedding_dim, seed=resolved.induction.embedding_seed)
    commands = TaxonomyCommandService(
        repository=repository,
        store=store,
        read_model=read_model,
        overrides=overrides,
        golden=golden,
        reports=reports,
        publisher=publisher,
        cache=cache,
        embedder=embedder,
        labeler=labeler,
        judge=judge,
        settings=resolved,
        metrics=metrics,
        clock=SystemClock(),
    )
    queries = TaxonomyQueryService(
        store=store,
        read_model=read_model,
        reports=reports,
        overrides=overrides,
        cache=cache,
        settings=resolved,
        metrics=metrics,
    )
    container = Container(
        settings=resolved,
        metrics=metrics,
        mediator=build_mediator(commands, queries, metrics),
        commands=commands,
        queries=queries,
        publisher=publisher,
        tracing_enabled=tracing,
    )
    container._closers.extend(closers)
    _log.info("container ready", extra=container.describe())
    return container


def _build_storage(settings: Settings, closers: list) -> tuple:
    if settings.use_postgres:
        try:
            from .adapters.postgres import PostgresRepository  # noqa: PLC0415

            lazy = _LazyPostgres(settings, PostgresRepository, closers)
            return (lazy, lazy.store, lazy.read_model, lazy.overrides, lazy.golden, lazy.reports)
        except ImportError as exc:
            _log.warning("asyncpg unavailable; using in-memory storage", extra={"error": str(exc)})
    return (
        InMemoryFeedbackRepository(shards=settings.db_shards),
        InMemoryTaxonomyStore(),
        InMemoryAssignmentReadModel(),
        InMemoryOverrideStore(),
        InMemoryGoldenSetStore(),
        InMemoryReportStore(),
    )


class _LazyPostgres:
    """Defers pool creation to the first call, from inside a running loop.

    `build_container` is synchronous - it may be called at import time, from a
    test, or from a CLI with no event loop. Creating an asyncpg pool there would
    either fail or bind the pool to the wrong loop, so the connection is opened
    on first use instead.
    """

    __slots__ = ("_factory", "_lock", "_repo", "_settings")

    def __init__(self, settings: Settings, factory, closers: list) -> None:  # noqa: ANN001
        import asyncio  # noqa: PLC0415

        self._settings = settings
        self._factory = factory
        self._repo = None
        self._lock = asyncio.Lock()
        closers.append(self.aclose)

    async def _resolve(self):  # noqa: ANN202
        if self._repo is None:
            async with self._lock:
                if self._repo is None:
                    self._repo = await self._factory.connect(self._settings)
        return self._repo

    def __getattr__(self, name: str):  # noqa: ANN204
        async def call(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
            repo = await self._resolve()
            return await getattr(repo, name)(*args, **kwargs)

        return call

    # The single Postgres adapter satisfies six ports; expose it under each name
    # so the service sees six collaborators rather than one god object.
    @property
    def store(self):  # noqa: ANN201
        return _PortView(self, {"get": "get_version"})

    @property
    def read_model(self):  # noqa: ANN201
        return _PortView(self, {})

    @property
    def overrides(self):  # noqa: ANN201
        return _PortView(self, {"list_for_tenant": "list_overrides"})

    @property
    def golden(self):  # noqa: ANN201
        return _PortView(self, {})

    @property
    def reports(self):  # noqa: ANN201
        return _PortView(self, {"get": "get_report"})

    async def aclose(self) -> None:
        if self._repo is not None:
            await self._repo.aclose()
            self._repo = None


class _PortView:
    """Renames a few methods so one adapter can satisfy ports with clashing names."""

    __slots__ = ("_aliases", "_target")

    def __init__(self, target: _LazyPostgres, aliases: dict[str, str]) -> None:
        self._target = target
        self._aliases = aliases

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._target, self._aliases.get(name, name))


def _build_publisher(settings: Settings, metrics: Metrics, closers: list):  # noqa: ANN202
    if settings.use_kafka:
        try:
            from .adapters.messaging import KafkaEventPublisher  # noqa: PLC0415

            _log.info("kafka configured; publisher starts on first use")
            return _LazyKafka(settings, metrics, KafkaEventPublisher, closers)
        except ImportError as exc:
            _log.warning("aiokafka unavailable; using in-process bus", extra={"error": str(exc)})
    return InMemoryEventPublisher(metrics=metrics)


class _LazyKafka:
    """Same deferral trick as `_LazyPostgres`, for the producer."""

    __slots__ = ("_factory", "_fallback", "_lock", "_metrics", "_publisher", "_settings")

    def __init__(self, settings: Settings, metrics: Metrics, factory, closers: list) -> None:  # noqa: ANN001
        import asyncio  # noqa: PLC0415

        self._settings = settings
        self._metrics = metrics
        self._factory = factory
        self._publisher = None
        self._fallback = InMemoryEventPublisher(metrics=metrics)
        self._lock = asyncio.Lock()
        closers.append(self.aclose)

    async def _resolve(self):  # noqa: ANN202
        if self._publisher is None:
            async with self._lock:
                if self._publisher is None:
                    try:
                        self._publisher = await self._factory.create(self._settings, self._metrics)
                    except Exception as exc:  # noqa: BLE001
                        _log.warning("kafka unreachable; buffering in process", extra={"error": str(exc)})
                        return self._fallback
        return self._publisher

    async def publish(self, event: object) -> None:
        await (await self._resolve()).publish(event)

    async def publish_batch(self, events) -> None:  # noqa: ANN001
        await (await self._resolve()).publish_batch(events)

    async def aclose(self) -> None:
        if self._publisher is not None:
            await self._publisher.aclose()
            self._publisher = None


def _build_cache(settings: Settings, metrics: Metrics, closers: list):  # noqa: ANN202
    if settings.use_redis:
        try:
            from .adapters.redisx import RedisCache  # noqa: PLC0415

            cache = RedisCache.create(settings, metrics)
            closers.append(cache.aclose)
            return cache
        except Exception as exc:  # noqa: BLE001 - a cache is never worth a failed boot
            _log.warning("redis unavailable; using in-process cache", extra={"error": str(exc)})
    return InMemoryCache()


def _build_agent(settings: Settings, metrics: Metrics, closers: list):  # noqa: ANN202
    fallback_labeler = DeterministicLabeler()
    fallback_judge = HeuristicJudge()
    if not settings.use_llm:
        return fallback_labeler, fallback_judge
    try:
        from .adapters.agent.client import OpenAICompatibleClient  # noqa: PLC0415
        from .adapters.agent.judge import AgenticJudge  # noqa: PLC0415
        from .adapters.agent.labeler import AgenticLabeler  # noqa: PLC0415
    except ImportError as exc:
        _log.warning("httpx unavailable; using deterministic labelling", extra={"error": str(exc)})
        return fallback_labeler, fallback_judge

    client = OpenAICompatibleClient(
        base_url=settings.llm_base_url or "",
        api_key=settings.llm_api_key or "",
        model=settings.llm_model,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    closers.append(client.aclose)
    policy = ResiliencePolicy(settings.resilience.to_policy_config())
    labeler = AgenticLabeler(
        client,
        policy,
        metrics,
        fallback=fallback_labeler,
        budget=settings.llm_max_calls_per_induction,
    )
    judge = AgenticJudge(client, policy, metrics, fallback=fallback_judge)
    return labeler, judge


__all__ = ["Container", "build_container"]
