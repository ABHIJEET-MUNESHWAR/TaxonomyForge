"""Shared fixtures.

Two principles hold across the suite:

* **No wall-clock.** Every fixture that needs time takes an injectable clock, so
  there is not one `sleep` in the suite and no test can be flaky because a
  machine was busy.
* **Real objects over mocks.** The in-memory adapters are the same code paths
  production uses through the same ports, so a passing test means the wiring
  works, not that a mock was configured to agree with itself.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from taxonomyforge.adapters.agent.judge import HeuristicJudge
from taxonomyforge.adapters.agent.labeler import DeterministicLabeler
from taxonomyforge.adapters.memory import (
    InMemoryAssignmentReadModel,
    InMemoryCache,
    InMemoryFeedbackRepository,
    InMemoryGoldenSetStore,
    InMemoryOverrideStore,
    InMemoryReportStore,
    InMemoryTaxonomyStore,
)
from taxonomyforge.adapters.messaging import InMemoryEventPublisher
from taxonomyforge.app.messages import FeedbackInput
from taxonomyforge.app.ports import FixedClock
from taxonomyforge.app.service import TaxonomyCommandService, TaxonomyQueryService, build_mediator
from taxonomyforge.config.settings import Settings
from taxonomyforge.domain.embedding import HashingEmbedder
from taxonomyforge.domain.model import (
    NodeId,
    NodeOrigin,
    TaxonomyNode,
    TaxonomyVersion,
    TenantId,
    Vector,
    VersionId,
    VersionStatus,
)
from taxonomyforge.observability.metrics import new_metrics

START = datetime(2024, 1, 1, tzinfo=UTC)

# Four clearly separable themes. Separable on purpose: a test that asserts
# "clustering found the themes" is only meaningful if the themes are real.
THEMES = {
    "export": [
        "the csv export fails for large reports",
        "exporting a report to csv times out every time",
        "csv export never finishes for big reports",
        "report export to csv keeps failing",
        "large csv export times out",
        "cannot export a large report as csv",
    ],
    "billing": [
        "billing charged my card twice this month",
        "i was double charged on my invoice",
        "duplicate billing charge on my card",
        "my invoice shows a double charge",
        "charged twice for the same invoice",
        "billing double charged my card again",
    ],
    "crash": [
        "the mobile app crashes when i log in",
        "app crashes on login every single time",
        "mobile app crash after login screen",
        "login crashes the mobile app",
        "the app crashed when logging in",
        "crash on the login screen of the app",
    ],
    "search": [
        "search returns no results for valid queries",
        "cannot find anything with the search box",
        "the search box returns zero results",
        "search finds no results for my query",
        "searching returns nothing at all",
        "no search results for a valid query",
    ],
}


@pytest.fixture
def settings() -> Settings:
    """Defaults with the gate relaxed - most tests are not about the gate."""
    base = Settings()
    return base


@pytest.fixture
def metrics():
    return new_metrics()


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(START)


@pytest.fixture
def repository() -> InMemoryFeedbackRepository:
    return InMemoryFeedbackRepository(shards=4)


@pytest.fixture
def store() -> InMemoryTaxonomyStore:
    return InMemoryTaxonomyStore()


@pytest.fixture
def read_model() -> InMemoryAssignmentReadModel:
    return InMemoryAssignmentReadModel()


@pytest.fixture
def overrides() -> InMemoryOverrideStore:
    return InMemoryOverrideStore()


@pytest.fixture
def golden() -> InMemoryGoldenSetStore:
    return InMemoryGoldenSetStore()


@pytest.fixture
def reports() -> InMemoryReportStore:
    return InMemoryReportStore()


@pytest.fixture
def publisher(metrics) -> InMemoryEventPublisher:
    return InMemoryEventPublisher(metrics=metrics)


@pytest.fixture
def cache() -> InMemoryCache:
    return InMemoryCache()


@pytest.fixture
def embedder(settings) -> HashingEmbedder:
    return HashingEmbedder(dim=settings.induction.embedding_dim, seed=settings.induction.embedding_seed)


@pytest.fixture
def commands(
    repository, store, read_model, overrides, golden, reports, publisher, cache, embedder, settings, metrics, clock
) -> TaxonomyCommandService:
    return TaxonomyCommandService(
        repository=repository,
        store=store,
        read_model=read_model,
        overrides=overrides,
        golden=golden,
        reports=reports,
        publisher=publisher,
        cache=cache,
        embedder=embedder,
        labeler=DeterministicLabeler(),
        judge=HeuristicJudge(),
        settings=settings,
        metrics=metrics,
        clock=clock,
    )


@pytest.fixture
def queries(store, read_model, reports, overrides, cache, settings, metrics) -> TaxonomyQueryService:
    return TaxonomyQueryService(
        store=store,
        read_model=read_model,
        reports=reports,
        overrides=overrides,
        cache=cache,
        settings=settings,
        metrics=metrics,
    )


@pytest.fixture
def mediator(commands, queries, metrics):
    return build_mediator(commands, queries, metrics)


def feedback_batch(themes: tuple[str, ...] = ("export", "billing", "crash"), *, prefix: str = "r"):
    """Build a deterministic ingest batch from the theme corpus."""
    records: list[FeedbackInput] = []
    index = 0
    for theme in themes:
        for text in THEMES[theme]:
            records.append(
                FeedbackInput(
                    external_id=f"{prefix}-{index}",
                    text=text,
                    source="support_ticket",
                    created_at=START + timedelta(days=index),
                )
            )
            index += 1
    return tuple(records)


def make_node(node_id: str, label: str, values: list[float], *, version: str = "v1", size: int = 5) -> TaxonomyNode:
    return TaxonomyNode(
        id=NodeId(node_id),
        label=label,
        centroid=Vector.of(values),
        version_id=VersionId(version),
        size=size,
        origin=NodeOrigin.INDUCED,
    )


def make_version(
    tenant: str = "acme",
    version: str = "v1",
    nodes: tuple[TaxonomyNode, ...] = (),
    status: VersionStatus = VersionStatus.CANDIDATE,
) -> TaxonomyVersion:
    return TaxonomyVersion(
        id=VersionId(version),
        tenant_id=TenantId(tenant),
        nodes=nodes,
        created_at=START,
        status=status,
    )
