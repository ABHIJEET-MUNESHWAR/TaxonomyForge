"""Prometheus instrumentation following the RED and USE methods.

RED (per request): Rate, Errors, Duration.
USE (per resource): Utilisation, Saturation, Errors - here the bulkhead gauge,
the breaker-state gauge and the rate-limit rejection counter.

Every collector lives in a private registry created per process so tests can
assert on metric values without global-state bleed between test modules.

The domain-specific collectors are chosen so the two things that actually break
this service are visible without a query: taxonomy *instability* (ids churning
between retrains) and *silent LLM degradation* (labels quietly coming from the
deterministic fallback rather than the model).
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

_LATENCY_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
_BREAKER_CODES = {"closed": 0.0, "half_open": 0.5, "open": 1.0}


@dataclass(slots=True)
class Metrics:
    """All collectors for one process, bound to one registry."""

    registry: CollectorRegistry
    requests: Counter = field(init=False)
    latency: Histogram = field(init=False)
    records_ingested: Counter = field(init=False)
    records_rejected: Counter = field(init=False)
    reasons_mined: Counter = field(init=False)
    reason_spans: Histogram = field(init=False)
    embeddings: Counter = field(init=False)
    cluster_k: Histogram = field(init=False)
    cluster_iterations: Histogram = field(init=False)
    cluster_silhouette: Gauge = field(init=False)
    taxonomy_nodes: Gauge = field(init=False)
    taxonomy_depth: Gauge = field(init=False)
    versions: Counter = field(init=False)
    evolution_proposals: Counter = field(init=False)
    id_retention: Gauge = field(init=False)
    label_churn: Gauge = field(init=False)
    adjusted_rand: Gauge = field(init=False)
    centroid_drift: Histogram = field(init=False)
    assignments: Counter = field(init=False)
    abstain_rate: Gauge = field(init=False)
    calibration_ece: Gauge = field(init=False)
    quality_gate: Counter = field(init=False)
    quality_macro_f1: Gauge = field(init=False)
    overrides: Counter = field(init=False)
    saga_steps: Counter = field(init=False)
    label_source: Counter = field(init=False)
    label_verification: Counter = field(init=False)
    judge_scores: Histogram = field(init=False)
    llm_tokens: Counter = field(init=False)
    breaker_state: Gauge = field(init=False)
    bulkhead_in_flight: Gauge = field(init=False)
    rate_limited: Counter = field(init=False)
    retries: Counter = field(init=False)
    events_published: Counter = field(init=False)
    cache: Counter = field(init=False)
    batch_size: Histogram = field(init=False)

    def __post_init__(self) -> None:
        self.requests = Counter(
            "tf_requests_total",
            "Requests handled, by operation and outcome.",
            ["operation", "outcome"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "tf_request_duration_seconds",
            "Request latency by operation.",
            ["operation"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.records_ingested = Counter(
            "tf_records_ingested_total",
            "Feedback records accepted, by tenant and source.",
            ["tenant", "source"],
            registry=self.registry,
        )
        self.records_rejected = Counter(
            "tf_records_rejected_total",
            "Feedback records rejected, by reason (duplicate, invalid, empty).",
            ["reason"],
            registry=self.registry,
        )
        self.reasons_mined = Counter(
            "tf_reasons_mined_total", "Reason spans extracted from feedback text.", registry=self.registry
        )
        self.reason_spans = Histogram(
            "tf_reason_spans_per_record",
            "Reason spans mined per feedback record.",
            buckets=(0, 1, 2, 3, 5, 8, 13, 21),
            registry=self.registry,
        )
        self.embeddings = Counter(
            "tf_embeddings_total", "Vectors produced, by embedder.", ["embedder"], registry=self.registry
        )
        self.cluster_k = Histogram(
            "tf_cluster_k",
            "Selected cluster count per induction run.",
            buckets=(2, 4, 8, 12, 16, 24, 32, 48, 64),
            registry=self.registry,
        )
        self.cluster_iterations = Histogram(
            "tf_cluster_iterations",
            "Lloyd iterations until the centroid shift met tolerance.",
            buckets=(1, 2, 4, 8, 16, 32, 64, 128),
            registry=self.registry,
        )
        self.cluster_silhouette = Gauge(
            "tf_cluster_silhouette", "Mean silhouette of the selected clustering.", registry=self.registry
        )
        self.taxonomy_nodes = Gauge(
            "tf_taxonomy_nodes", "Nodes in the latest candidate taxonomy.", ["tenant"], registry=self.registry
        )
        self.taxonomy_depth = Gauge(
            "tf_taxonomy_depth", "Deepest level in the latest candidate taxonomy.", ["tenant"], registry=self.registry
        )
        self.versions = Counter(
            "tf_versions_total",
            "Taxonomy version transitions, by status (draft, candidate, promoted, rejected).",
            ["status"],
            registry=self.registry,
        )
        self.evolution_proposals = Counter(
            "tf_evolution_proposals_total",
            "Evolution proposals emitted, by kind (match, rename, split, merge, new, deprecate).",
            ["kind"],
            registry=self.registry,
        )
        self.id_retention = Gauge(
            "tf_id_retention_ratio",
            "Share of previous node ids carried into the new version. The headline stability number.",
            ["tenant"],
            registry=self.registry,
        )
        self.label_churn = Gauge(
            "tf_label_churn_ratio",
            "Share of retained ids whose label text changed.",
            ["tenant"],
            registry=self.registry,
        )
        self.adjusted_rand = Gauge(
            "tf_adjusted_rand_index",
            "ARI between the previous and the new assignment partitions.",
            ["tenant"],
            registry=self.registry,
        )
        self.centroid_drift = Histogram(
            "tf_centroid_drift",
            "Cosine distance a retained node's centroid moved between versions.",
            buckets=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0),
            registry=self.registry,
        )
        self.assignments = Counter(
            "tf_assignments_total",
            "Records classified, by outcome (assigned, abstained).",
            ["outcome"],
            registry=self.registry,
        )
        self.abstain_rate = Gauge("tf_abstain_ratio", "Share of the last batch that abstained.", registry=self.registry)
        self.calibration_ece = Gauge(
            "tf_calibration_ece",
            "Expected calibration error of the confidence estimator, by method.",
            ["method"],
            registry=self.registry,
        )
        self.quality_gate = Counter(
            "tf_quality_gate_total",
            "Quality-gate verdicts, by outcome (pass, fail).",
            ["outcome"],
            registry=self.registry,
        )
        self.quality_macro_f1 = Gauge(
            "tf_quality_macro_f1", "Macro F1 of the last evaluated candidate.", ["tenant"], registry=self.registry
        )
        self.overrides = Counter(
            "tf_overrides_total",
            "Analyst overrides, by kind and outcome (applied, conflict).",
            ["kind", "outcome"],
            registry=self.registry,
        )
        self.saga_steps = Counter(
            "tf_saga_steps_total",
            "Induction-saga steps, by step and outcome (success, error, compensated).",
            ["step", "outcome"],
            registry=self.registry,
        )
        self.label_source = Counter(
            "tf_label_source_total",
            "Where each generated label came from (llm, repaired, fallback). A rising `fallback` "
            "share is silent LLM degradation.",
            ["source"],
            registry=self.registry,
        )
        self.label_verification = Counter(
            "tf_label_verification_total",
            "Grounding-verifier results (accepted, rejected).",
            ["result"],
            registry=self.registry,
        )
        self.judge_scores = Histogram(
            "tf_judge_score",
            "LLM-as-judge coherence scores, 0..1.",
            buckets=(0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
            registry=self.registry,
        )
        self.llm_tokens = Counter(
            "tf_llm_tokens_total", "Token budget consumed, by direction.", ["direction"], registry=self.registry
        )
        self.breaker_state = Gauge(
            "tf_circuit_breaker_state",
            "0 = closed, 0.5 = half-open, 1 = open.",
            ["dependency"],
            registry=self.registry,
        )
        self.bulkhead_in_flight = Gauge(
            "tf_bulkhead_in_flight", "In-flight operations per bulkhead.", ["dependency"], registry=self.registry
        )
        self.rate_limited = Counter(
            "tf_rate_limited_total", "Requests rejected by the rate limiter.", ["operation"], registry=self.registry
        )
        self.retries = Counter(
            "tf_retries_total", "Retry attempts, by dependency.", ["dependency"], registry=self.registry
        )
        self.events_published = Counter(
            "tf_events_published_total", "Domain events published.", ["event_type", "outcome"], registry=self.registry
        )
        self.cache = Counter("tf_cache_total", "Cache lookups by result.", ["result"], registry=self.registry)
        self.batch_size = Histogram(
            "tf_batch_size",
            "Items per ingestion batch.",
            buckets=(1, 8, 32, 128, 512, 2048, 8192),
            registry=self.registry,
        )

    @contextmanager
    def timed(self, operation: str) -> Iterator[None]:
        """Records duration always, and rate/errors by outcome. RED in one block."""
        start = time.perf_counter()
        outcome = "success"
        try:
            yield
        except Exception:
            outcome = "error"
            raise
        finally:
            self.latency.labels(operation=operation).observe(time.perf_counter() - start)
            self.requests.labels(operation=operation, outcome=outcome).inc()

    def record_breaker(self, dependency: str, state: str) -> None:
        self.breaker_state.labels(dependency=dependency).set(_BREAKER_CODES.get(state, 0.0))

    def record_taxonomy(self, tenant: str, nodes: int, depth: int) -> None:
        self.taxonomy_nodes.labels(tenant=tenant).set(nodes)
        self.taxonomy_depth.labels(tenant=tenant).set(depth)

    def record_stability(self, tenant: str, retention: float, churn: float, ari: float) -> None:
        self.id_retention.labels(tenant=tenant).set(retention)
        self.label_churn.labels(tenant=tenant).set(churn)
        self.adjusted_rand.labels(tenant=tenant).set(ari)

    def export(self) -> bytes:
        return generate_latest(self.registry)


def new_metrics() -> Metrics:
    return Metrics(CollectorRegistry())
