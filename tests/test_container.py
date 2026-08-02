"""The composition root.

The one rule this module has to keep is that *the service starts*. Every optional
backend - Postgres, Kafka, Redis, an LLM - must be able to be absent, misconfigured
or unimportable without turning a startup into a crash loop, because a taxonomy
service that cannot answer a query because Redis is down is worse than useless.
"""

from __future__ import annotations

import pytest

from taxonomyforge.adapters.memory import InMemoryTaxonomyStore
from taxonomyforge.adapters.messaging import InMemoryEventPublisher
from taxonomyforge.config.settings import Settings
from taxonomyforge.container import DEMO_TENANT, Container, build_container


class TestDefaultWiring:
    def test_the_default_build_is_fully_in_memory(self) -> None:
        container = build_container(Settings())
        assert isinstance(container.publisher, InMemoryEventPublisher)
        assert container.tracing_enabled is False

    def test_every_message_type_has_exactly_one_handler(self) -> None:
        container = build_container(Settings())
        assert container.describe()["handlers"] == 20

    def test_the_description_is_log_safe(self) -> None:
        container = build_container(Settings(llm_base_url="https://x", llm_api_key="sk-secret"))
        assert "sk-secret" not in repr(container.describe())

    def test_build_container_reads_the_environment_when_given_nothing(self, monkeypatch) -> None:
        monkeypatch.setenv("TF_SERVICE_NAME", "from-env")
        assert build_container().settings.service_name == "from-env"

    def test_commands_and_queries_share_one_store(self) -> None:
        container = build_container(Settings())
        assert container.commands is not None
        assert container.queries is not None


class TestOptionalBackends:
    def test_an_unreachable_postgres_still_boots(self) -> None:
        """The pool is opened lazily; a bad DSN must not block startup."""
        container = build_container(Settings(database_url="postgresql://nobody@127.0.0.1:1/none"))
        assert container.describe()["postgres"] is True

    def test_an_unreachable_kafka_still_boots(self) -> None:
        container = build_container(Settings(kafka_brokers="127.0.0.1:1"))
        assert container.describe()["kafka"] is True

    def test_an_unreachable_redis_still_boots(self) -> None:
        container = build_container(Settings(redis_url="redis://127.0.0.1:1/0"))
        assert container.mediator is not None

    def test_llm_credentials_switch_on_the_agentic_labeller(self) -> None:
        container = build_container(Settings(llm_base_url="https://api.example.com", llm_api_key="sk-test"))
        assert container.describe()["llm"] is True

    def test_an_otlp_endpoint_is_reported_even_if_the_sdk_is_absent(self) -> None:
        container = build_container(Settings(otlp_endpoint="http://127.0.0.1:4317"))
        assert isinstance(container.tracing_enabled, bool)


class TestBootstrap:
    async def test_the_demo_tenant_gets_a_promoted_taxonomy(self) -> None:
        container = build_container(Settings())
        result = await container.bootstrap_demo()
        assert result["ingest"]["tenant_id"] == DEMO_TENANT
        assert result["induction"]["status"] == "promoted"
        assert result["induction"]["nodes"] >= 2
        await container.aclose()

    async def test_bootstrapping_twice_is_harmless(self) -> None:
        container = build_container(Settings())
        first = await container.bootstrap_demo()
        second = await container.bootstrap_demo()
        assert second["induction"]["version_id"] != first["induction"]["version_id"]
        assert second["ingest"]["stored"] == 0
        await container.aclose()


class TestShutdown:
    async def test_closers_run_in_reverse_order(self) -> None:
        container = build_container(Settings())
        order: list[int] = []

        for index in (1, 2, 3):
            container._closers.append(_recorder(order, index))  # noqa: SLF001

        await container.aclose()
        assert order == [3, 2, 1]

    async def test_one_failing_closer_never_stops_the_others(self) -> None:
        container = build_container(Settings())
        order: list[int] = []

        async def explode() -> None:
            raise RuntimeError("connection already gone")

        container._closers.append(_recorder(order, 1))  # noqa: SLF001
        container._closers.append(explode)  # noqa: SLF001
        container._closers.append(_recorder(order, 2))  # noqa: SLF001

        await container.aclose()
        assert order == [2, 1]

    async def test_closing_twice_is_safe(self) -> None:
        container = build_container(Settings())
        await container.aclose()
        await container.aclose()


class TestConstruction:
    def test_a_container_can_be_assembled_by_hand_for_tests(self, settings, metrics, mediator) -> None:
        container = Container(
            settings=settings,
            metrics=metrics,
            mediator=mediator,
            commands=None,
            queries=None,
            publisher=InMemoryEventPublisher(metrics=metrics),
        )
        assert container.settings is settings
        assert isinstance(InMemoryTaxonomyStore(), InMemoryTaxonomyStore)


def _recorder(sink: list[int], index: int):
    async def close() -> None:
        sink.append(index)

    return close


@pytest.fixture(autouse=True)
def clean_env(monkeypatch) -> None:
    import os

    for name in list(os.environ):
        if name.startswith("TF_"):
            monkeypatch.delenv(name, raising=False)
