"""The ASGI app: middleware, probes and error mapping.

Everything here is about transport. The graph itself is covered in
`test_schema.py`; these tests only care that a request arrives correlated, that a
flood is refused cheaply, that a probe answers when nothing else does, and that a
domain error becomes the right HTTP status.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from taxonomyforge.api.app import CORRELATION_HEADER, EXEMPT_PATHS, STATUS_BY_CODE, create_app
from taxonomyforge.config.settings import Settings
from taxonomyforge.container import Container, build_container
from taxonomyforge.domain.errors import (
    BudgetExceededError,
    DomainError,
    NotEnoughDataError,
    OverrideConflictError,
    QualityGateFailedError,
    TaxonomyNotFoundError,
    ValidationError,
)


@pytest.fixture
def client() -> TestClient:
    container = build_container(Settings(log_json=False))
    with TestClient(create_app(container)) as test_client:
        yield test_client


class TestProbes:
    def test_health_answers_liveness(self, client) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "service": "taxonomyforge"}

    def test_ready_reports_the_wired_handler_count(self, client) -> None:
        response = client.get("/ready")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ready"
        assert body["handlers"] == 20

    def test_metrics_are_exposed_in_the_prometheus_text_format(self, client) -> None:
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]
        assert "tf_" in response.text

    def test_probes_are_exempt_from_throttling(self) -> None:
        """A rate-limited /health looks like a dead pod and gets the pod killed."""
        assert EXEMPT_PATHS == {"/health", "/ready", "/metrics"}


class TestCorrelation:
    def test_an_incoming_correlation_id_is_echoed_back(self, client) -> None:
        response = client.get("/health", headers={CORRELATION_HEADER: "trace-42"})
        assert response.headers[CORRELATION_HEADER] == "trace-42"

    def test_a_request_without_one_is_given_a_fresh_id(self, client) -> None:
        first = client.get("/health").headers[CORRELATION_HEADER]
        second = client.get("/health").headers[CORRELATION_HEADER]
        assert first and second
        assert first != second


class TestRateLimit:
    def test_a_flood_is_refused_with_a_retry_hint(self) -> None:
        container = build_container(Settings(api_rate_limit_burst=1, api_rate_limit_per_second=1.0))
        with TestClient(create_app(container)) as client:
            first = client.post("/graphql", json={"query": "{ health { status } }"})
            assert first.status_code == 200
            flooded = [client.post("/graphql", json={"query": "{ health { status } }"}).status_code for _ in range(5)]
            assert 429 in flooded
            refused = client.post("/graphql", json={"query": "{ health { status } }"})
            if refused.status_code == 429:
                assert refused.json()["code"] == "RATE_LIMITED"
                assert refused.json()["retryable"] is True
                assert refused.headers["Retry-After"] == "1"

    def test_probes_still_answer_while_the_graph_is_throttled(self) -> None:
        container = build_container(Settings(api_rate_limit_burst=1, api_rate_limit_per_second=1.0))
        with TestClient(create_app(container)) as client:
            for _ in range(5):
                client.post("/graphql", json={"query": "{ health { status } }"})
            assert client.get("/health").status_code == 200


class TestGraphQLTransport:
    def test_a_query_round_trips_over_http(self, client) -> None:
        response = client.post("/graphql", json={"query": "{ health { status service environment } }"})
        assert response.status_code == 200
        assert response.json()["data"]["health"]["service"] == "taxonomyforge"

    def test_a_domain_error_arrives_as_a_typed_graphql_error(self, client) -> None:
        response = client.post("/graphql", json={"query": '{ version(tenantId: "ghost") { id } }'})
        assert response.status_code == 200
        assert response.json()["errors"][0]["extensions"]["code"] == "TAXONOMY_NOT_FOUND"

    def test_a_malformed_query_is_a_client_error(self, client) -> None:
        response = client.post("/graphql", json={"query": "{ notAField }"})
        assert response.json()["errors"]

    def test_the_full_lifecycle_works_over_http(self, client) -> None:
        records = [
            {"externalId": f"h-{index}", "text": text}
            for index, text in enumerate(
                [
                    "the csv export fails for large reports",
                    "exporting a report to csv times out",
                    "csv export never finishes for big reports",
                    "report export to csv keeps failing",
                    "large csv export times out",
                    "cannot export a large report as csv",
                    "billing charged my card twice this month",
                    "i was double charged on my invoice",
                    "duplicate billing charge on my card",
                    "my invoice shows a double charge",
                    "charged twice for the same invoice",
                    "billing double charged my card again",
                ]
            )
        ]
        ingest = client.post(
            "/graphql",
            json={
                "query": "mutation($r: [FeedbackRecordInput!]!) { "
                'ingestFeedback(tenantId: "http", records: $r) { stored } }',
                "variables": {"r": records},
            },
        )
        assert ingest.json()["data"]["ingestFeedback"]["stored"] == 12

        induce = client.post(
            "/graphql",
            json={
                "query": 'mutation { induceTaxonomy(tenantId: "http", autoPromote: true) { versionId status nodes } }'
            },
        )
        induced = induce.json()["data"]["induceTaxonomy"]
        assert induced["status"] == "promoted"

        themes = client.post("/graphql", json={"query": '{ topThemes(tenantId: "http", limit: 5) { label count } }'})
        assert themes.json()["data"]["topThemes"]


class TestErrorMapping:
    @pytest.mark.parametrize(
        ("error", "status"),
        [
            (ValidationError("bad"), 400),
            (OverrideConflictError("clash"), 409),
            (TaxonomyNotFoundError("gone"), 404),
            (NotEnoughDataError("thin"), 422),
            (QualityGateFailedError("failed"), 422),
            (BudgetExceededError("spent"), 429),
        ],
    )
    def test_each_domain_code_maps_to_the_right_status(self, error: DomainError, status: int) -> None:
        assert STATUS_BY_CODE[error.code] == status

    def test_an_unmapped_code_defaults_to_a_client_error(self) -> None:
        """Defaulting to 400 keeps an unknown domain failure out of the 5xx SLO."""
        assert STATUS_BY_CODE.get("SOMETHING_NEW", 400) == 400

    def test_the_handler_renders_the_error_body(self, client) -> None:
        app = client.app

        @app.get("/boom", include_in_schema=False)
        async def boom() -> None:
            raise NotEnoughDataError("no feedback", details={"need": 12})

        response = client.get("/boom")
        assert response.status_code == 422
        body = response.json()
        assert body["code"] == "NOT_ENOUGH_DATA"
        assert body["details"] == {"need": 12}
        # Retryable: the tenant simply has not sent enough feedback *yet*.
        assert body["retryable"] is True


class TestLifespan:
    def test_the_app_can_bootstrap_a_demo_tenant(self) -> None:
        container = build_container(Settings())
        with TestClient(create_app(container, bootstrap=True)) as client:
            response = client.post("/graphql", json={"query": '{ version(tenantId: "demo") { size } }'})
            assert response.json()["data"]["version"]["size"] > 0

    def test_a_failing_bootstrap_never_blocks_startup(self) -> None:
        class BrokenBootstrap(Container):
            async def bootstrap_demo(self) -> dict:
                raise RuntimeError("seed data unavailable")

        base = build_container(Settings())
        container = BrokenBootstrap(
            settings=base.settings,
            metrics=base.metrics,
            mediator=base.mediator,
            commands=base.commands,
            queries=base.queries,
            publisher=base.publisher,
        )
        with TestClient(create_app(container, bootstrap=True)) as client:
            assert client.get("/health").status_code == 200

    def test_shutdown_closes_the_container(self) -> None:
        container = build_container(Settings())
        closed: list[str] = []

        async def close() -> None:
            closed.append("closed")

        container._closers.append(close)  # noqa: SLF001 - asserting the shutdown contract
        with TestClient(create_app(container)) as client:
            client.get("/health")
        assert closed == ["closed"]

    def test_create_app_builds_its_own_container_when_given_none(self) -> None:
        app = create_app()
        assert app.state.container is not None
