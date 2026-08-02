"""The GraphQL schema: the entire public surface of TaxonomyForge.

GraphQL rather than REST because the read model is a graph that different callers
slice differently. A dashboard wants labels and counts; a triage tool wants one
record's assignments with confidence; an analyst reviewing a retrain wants the
evolution diff and nothing else. Under REST that is either six endpoints that
over-fetch or six endpoints that under-fetch and get chained.

Two rules hold throughout:

1. **Resolvers never contain logic.** Each one builds a message, sends it through
   the mediator, and shapes the reply. Validation lives in the message, business
   rules live in the service.
2. **Domain errors become typed GraphQL errors,** not 500s. `_raise_domain`
   attaches `code`, `retryable` and `details` to `extensions` so a client can
   branch on `QUALITY_GATE_FAILED` without parsing English.
"""

from __future__ import annotations

import inspect
from datetime import datetime
from typing import Any

import strawberry
from graphql import GraphQLError
from strawberry.extensions import SchemaExtension

from ..app.messages import (
    ApplyOverride,
    ClassifyBatch,
    EvaluateQuality,
    EvolutionReport,
    FeedbackInput,
    GetNode,
    GetVersion,
    HealthQuery,
    InduceTaxonomy,
    IngestFeedback,
    ListOverrides,
    ListVersions,
    PromoteVersion,
    QualityReportQuery,
    RecordAssignments,
    RegisterGoldenLabels,
    RejectVersion,
    StabilityReportQuery,
    ThemeTrend,
    TopThemes,
)
from ..domain.errors import DomainError
from .context import Context
from .mappers import json_scalar, safe_float


def _raise_domain(exc: DomainError) -> GraphQLError:
    """Turn a domain failure into a machine-readable GraphQL error."""
    return GraphQLError(
        str(exc),
        extensions={"code": exc.code, "retryable": exc.retryable, "details": exc.details},
    )


async def _send(info: strawberry.Info, message: object) -> Any:
    context: Context = info.context
    try:
        return await context.mediator.send(message)
    except DomainError as exc:
        raise _raise_domain(exc) from exc


class DomainErrorExtension(SchemaExtension):
    """Type every domain failure, wherever in a resolver it was raised.

    Wrapping only the mediator call is not enough: messages validate in their
    `__post_init__`, so an empty batch or a blank tenant id fails *before* the
    send and would otherwise reach the client as an untyped INTERNAL_SERVER_ERROR
    with no `code` to branch on. Hooking field resolution instead means a client
    sees the same typed error whether the input was rejected at the edge or the
    gate rejected it nine steps into the saga.
    """

    async def resolve(self, _next, root, info, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN201
        try:
            result = _next(root, info, *args, **kwargs)
            return await result if inspect.isawaitable(result) else result
        except DomainError as exc:
            raise _raise_domain(exc) from exc


# --------------------------------------------------------------------- types #


@strawberry.type
class Node:
    id: str
    label: str
    description: str
    parent_id: str | None
    level: int
    size: int
    version_id: str
    origin: str


@strawberry.type
class NodeDetail:
    node: Node
    children: list[Node]


@strawberry.type
class Version:
    id: str
    tenant_id: str
    status: str
    size: int
    depth: int
    created_at: str
    parent_version_id: str | None
    nodes: list[Node]


@strawberry.type
class VersionSummary:
    id: str
    status: str
    nodes: int
    depth: int
    created_at: str
    parent_version_id: str | None


@strawberry.type
class Theme:
    node_id: str
    label: str
    count: int


@strawberry.type
class TrendPoint:
    bucket: str
    count: int


@strawberry.type
class AssignmentType:
    record_id: str
    node_id: str
    raw_score: float
    confidence: float
    abstained: bool


@strawberry.type
class CandidateType:
    node_id: str
    label: str
    score: float


@strawberry.type
class DecisionType:
    record_id: str
    node_id: str | None
    confidence: float
    margin: float
    abstained: bool
    candidates: list[CandidateType]


@strawberry.type
class OverrideType:
    id: str
    kind: str
    author: str
    created_at: str
    node_ids: list[str]
    record_id: str | None
    label: str
    note: str


@strawberry.type
class Report:
    """Reports are polymorphic, so the body travels as a JSON string."""

    version_id: str
    payload: strawberry.scalars.JSON


@strawberry.type
class Stability:
    id_retention: float
    label_churn: float
    adjusted_rand_index: float
    mean_centroid_drift: float
    retained: int
    renamed: int
    new: int
    deprecated: int


@strawberry.type
class IngestResult:
    tenant_id: str
    submitted: int
    stored: int
    duplicates: int


@strawberry.type
class InductionResult:
    tenant_id: str
    version_id: str
    status: str
    nodes: int
    depth: int
    k: int
    silhouette: float
    coverage: float
    abstain_rate: float
    macro_f1: float
    gate_outcome: str
    stability: Stability
    payload: strawberry.scalars.JSON


@strawberry.type
class StatusResult:
    tenant_id: str
    version_id: str
    status: str


@strawberry.type
class OverrideResult:
    override_id: str
    kind: str
    applied: int


@strawberry.type
class ClassifyResult:
    version_id: str
    abstain_rate: float
    decisions: list[DecisionType]


@strawberry.type
class GoldenResult:
    tenant_id: str
    registered: int


@strawberry.type
class Health:
    status: str
    service: str
    environment: str


# -------------------------------------------------------------------- inputs #


@strawberry.input
class FeedbackRecordInput:
    external_id: str
    text: str
    source: str = "support_ticket"
    created_at: datetime | None = None
    language: str = "en"


@strawberry.input
class GoldenLabelInput:
    record_id: str
    node_id: str


# ------------------------------------------------------------- shape helpers #


def _node(payload: dict) -> Node:
    return Node(
        id=str(payload["id"]),
        label=str(payload["label"]),
        description=str(payload.get("description", "")),
        parent_id=payload.get("parent_id"),
        level=int(payload.get("level", 0)),
        size=int(payload.get("size", 0)),
        version_id=str(payload.get("version_id", "")),
        origin=str(payload.get("origin", "induced")),
    )


def _version(payload: dict) -> Version:
    return Version(
        id=str(payload["id"]),
        tenant_id=str(payload["tenant_id"]),
        status=str(payload["status"]),
        size=int(payload["size"]),
        depth=int(payload["depth"]),
        created_at=str(payload["created_at"]),
        parent_version_id=payload.get("parent_version_id"),
        nodes=[_node(node) for node in payload.get("nodes", [])],
    )


def _stability(payload: dict) -> Stability:
    return Stability(
        id_retention=safe_float(payload.get("id_retention")),
        label_churn=safe_float(payload.get("label_churn")),
        adjusted_rand_index=safe_float(payload.get("adjusted_rand_index")),
        mean_centroid_drift=safe_float(payload.get("mean_centroid_drift")),
        retained=int(payload.get("retained_ids", 0)),
        renamed=int(payload.get("renamed_ids", 0)),
        new=int(payload.get("new_ids", 0)),
        deprecated=int(payload.get("deprecated_ids", 0)),
    )


def _decision(payload: dict) -> DecisionType:
    assignment = payload.get("assignment", {})
    return DecisionType(
        record_id=str(payload.get("record_id", "")),
        node_id=assignment.get("node_id"),
        confidence=safe_float(assignment.get("confidence")),
        margin=safe_float(payload.get("margin")),
        abstained=bool(payload.get("abstained", False)),
        candidates=[
            CandidateType(
                node_id=str(candidate.get("node_id", "")),
                label=str(candidate.get("label", "")),
                score=safe_float(candidate.get("score")),
            )
            for candidate in payload.get("candidates", [])
        ],
    )


# -------------------------------------------------------------------- Query #


@strawberry.type
class Query:
    @strawberry.field(description="Fetch a taxonomy version; omit version_id for the promoted one.")
    async def version(self, info: strawberry.Info, tenant_id: str, version_id: str | None = None) -> Version:
        return _version(await _send(info, GetVersion(tenant_id=tenant_id, version_id=version_id)))

    @strawberry.field(description="List taxonomy versions newest first.")
    async def versions(self, info: strawberry.Info, tenant_id: str, limit: int = 20) -> list[VersionSummary]:
        rows = await _send(info, ListVersions(tenant_id=tenant_id, limit=limit))
        return [
            VersionSummary(
                id=str(row["id"]),
                status=str(row["status"]),
                nodes=int(row["nodes"]),
                depth=int(row["depth"]),
                created_at=str(row["created_at"]),
                parent_version_id=row.get("parent_version_id"),
            )
            for row in rows
        ]

    @strawberry.field(description="One node plus its immediate children.")
    async def node(
        self, info: strawberry.Info, tenant_id: str, node_id: str, version_id: str | None = None
    ) -> NodeDetail:
        payload = await _send(info, GetNode(tenant_id=tenant_id, node_id=node_id, version_id=version_id))
        return NodeDetail(node=_node(payload), children=[_node(child) for child in payload.get("children", [])])

    @strawberry.field(description="Highest-volume themes in the promoted taxonomy.")
    async def top_themes(self, info: strawberry.Info, tenant_id: str, limit: int = 10) -> list[Theme]:
        rows = await _send(info, TopThemes(tenant_id=tenant_id, limit=limit))
        return [Theme(node_id=str(row["node_id"]), label=str(row["label"]), count=int(row["count"])) for row in rows]

    @strawberry.field(description="Monthly volume for one theme.")
    async def theme_trend(
        self, info: strawberry.Info, tenant_id: str, node_id: str, buckets: int = 12
    ) -> list[TrendPoint]:
        rows = await _send(info, ThemeTrend(tenant_id=tenant_id, node_id=node_id, buckets=buckets))
        return [TrendPoint(bucket=str(row["bucket"]), count=int(row["count"])) for row in rows]

    @strawberry.field(description="Every assignment recorded for one feedback record.")
    async def record_assignments(self, info: strawberry.Info, tenant_id: str, record_id: str) -> list[AssignmentType]:
        rows = await _send(info, RecordAssignments(tenant_id=tenant_id, record_id=record_id))
        return [
            AssignmentType(
                record_id=str(row["record_id"]),
                node_id=str(row["node_id"]),
                raw_score=safe_float(row["raw_score"]),
                confidence=safe_float(row["confidence"]),
                abstained=bool(row["abstained"]),
            )
            for row in rows
        ]

    @strawberry.field(description="What changed between this version and its parent.")
    async def evolution_report(self, info: strawberry.Info, tenant_id: str, version_id: str | None = None) -> Report:
        payload = await _send(info, EvolutionReport(tenant_id=tenant_id, version_id=version_id))
        return Report(version_id=str(payload["version_id"]), payload=json_scalar(payload))

    @strawberry.field(description="Macro/micro F1, coverage and calibration for a version.")
    async def quality_report(self, info: strawberry.Info, tenant_id: str, version_id: str | None = None) -> Report:
        payload = await _send(info, QualityReportQuery(tenant_id=tenant_id, version_id=version_id))
        return Report(version_id=str(payload["version_id"]), payload=json_scalar(payload))

    @strawberry.field(description="ID retention, label churn and ARI for a version.")
    async def stability_report(self, info: strawberry.Info, tenant_id: str, version_id: str | None = None) -> Stability:
        payload = await _send(info, StabilityReportQuery(tenant_id=tenant_id, version_id=version_id))
        return _stability(payload)

    @strawberry.field(description="Analyst overrides recorded for a tenant, oldest first.")
    async def overrides(self, info: strawberry.Info, tenant_id: str) -> list[OverrideType]:
        rows = await _send(info, ListOverrides(tenant_id=tenant_id))
        return [
            OverrideType(
                id=str(row["id"]),
                kind=str(row["kind"]),
                author=str(row.get("author", "")),
                created_at=str(row.get("created_at", "")),
                node_ids=[str(value) for value in row.get("node_ids", [])],
                record_id=row.get("record_id"),
                label=str(row.get("label", "")),
                note=str(row.get("note", "")),
            )
            for row in rows
        ]

    @strawberry.field(description="Liveness probe exposed through the graph as well as /health.")
    async def health(self, info: strawberry.Info) -> Health:
        payload = await _send(info, HealthQuery())
        return Health(
            status=str(payload["status"]),
            service=str(payload["service"]),
            environment=str(payload["environment"]),
        )


# ----------------------------------------------------------------- Mutation #


@strawberry.type
class Mutation:
    @strawberry.mutation(description="Ingest a batch of feedback. Idempotent on (tenant, external_id).")
    async def ingest_feedback(
        self, info: strawberry.Info, tenant_id: str, records: list[FeedbackRecordInput]
    ) -> IngestResult:
        message = IngestFeedback(
            tenant_id=tenant_id,
            records=tuple(
                FeedbackInput(
                    external_id=record.external_id,
                    text=record.text,
                    source=record.source,
                    created_at=record.created_at,
                    language=record.language,
                )
                for record in records
            ),
        )
        payload = await _send(info, message)
        return IngestResult(
            tenant_id=str(payload["tenant_id"]),
            submitted=int(payload["submitted"]),
            stored=int(payload["stored"]),
            duplicates=int(payload["duplicates"]),
        )

    @strawberry.mutation(description="Run the induction saga and produce a candidate taxonomy.")
    async def induce_taxonomy(
        self,
        info: strawberry.Info,
        tenant_id: str,
        k_min: int | None = None,
        k_max: int | None = None,
        auto_promote: bool = False,
    ) -> InductionResult:
        payload = await _send(
            info,
            InduceTaxonomy(tenant_id=tenant_id, k_min=k_min, k_max=k_max, auto_promote=auto_promote),
        )
        return InductionResult(
            tenant_id=str(payload["tenant_id"]),
            version_id=str(payload["version_id"]),
            status=str(payload["status"]),
            nodes=int(payload["nodes"]),
            depth=int(payload["depth"]),
            k=int(payload["k"]),
            silhouette=safe_float(payload["silhouette"]),
            coverage=safe_float(payload["coverage"]),
            abstain_rate=safe_float(payload["abstain_rate"]),
            macro_f1=safe_float(payload["quality"].get("macro_f1")),
            gate_outcome=str(payload["gate"].get("outcome", "")),
            stability=_stability(payload["stability"]),
            payload=json_scalar(payload),
        )

    @strawberry.mutation(description="Promote a candidate version; re-projects assignments.")
    async def promote_version(
        self, info: strawberry.Info, tenant_id: str, version_id: str, force: bool = False
    ) -> StatusResult:
        payload = await _send(info, PromoteVersion(tenant_id=tenant_id, version_id=version_id, force=force))
        return StatusResult(
            tenant_id=str(payload["tenant_id"]),
            version_id=str(payload["version_id"]),
            status=str(payload["status"]),
        )

    @strawberry.mutation(description="Reject a candidate version, leaving the promoted one untouched.")
    async def reject_version(
        self, info: strawberry.Info, tenant_id: str, version_id: str, reason: str = ""
    ) -> StatusResult:
        payload = await _send(info, RejectVersion(tenant_id=tenant_id, version_id=version_id, reason=reason))
        return StatusResult(
            tenant_id=str(payload["tenant_id"]),
            version_id=str(payload["version_id"]),
            status=str(payload["status"]),
        )

    @strawberry.mutation(description="Record an analyst override; replayed on every future retrain.")
    async def apply_override(
        self,
        info: strawberry.Info,
        tenant_id: str,
        kind: str,
        node_ids: list[str] | None = None,
        record_id: str | None = None,
        label: str = "",
        labels: list[str] | None = None,
        author: str = "analyst",
        note: str = "",
    ) -> OverrideResult:
        payload = await _send(
            info,
            ApplyOverride(
                tenant_id=tenant_id,
                kind=kind,
                node_ids=tuple(node_ids or ()),
                record_id=record_id,
                label=label,
                labels=tuple(labels or ()),
                author=author,
                note=note,
            ),
        )
        return OverrideResult(
            override_id=str(payload["override_id"]),
            kind=str(payload["kind"]),
            applied=int(payload["applied"]),
        )

    @strawberry.mutation(description="Classify ad-hoc texts against a taxonomy without storing them.")
    async def classify_batch(
        self, info: strawberry.Info, tenant_id: str, texts: list[str], version_id: str | None = None
    ) -> ClassifyResult:
        payload = await _send(info, ClassifyBatch(tenant_id=tenant_id, texts=tuple(texts), version_id=version_id))
        return ClassifyResult(
            version_id=str(payload["version_id"]),
            abstain_rate=safe_float(payload["abstain_rate"]),
            decisions=[_decision(row) for row in payload["decisions"]],
        )

    @strawberry.mutation(description="Register golden record->node labels used by the quality gate.")
    async def register_golden_labels(
        self, info: strawberry.Info, tenant_id: str, labels: list[GoldenLabelInput]
    ) -> GoldenResult:
        payload = await _send(
            info,
            RegisterGoldenLabels(tenant_id=tenant_id, labels={item.record_id: item.node_id for item in labels}),
        )
        return GoldenResult(tenant_id=str(payload["tenant_id"]), registered=int(payload["registered"]))

    @strawberry.mutation(description="Re-score a version against the golden set on demand.")
    async def evaluate_quality(self, info: strawberry.Info, tenant_id: str, version_id: str | None = None) -> Report:
        payload = await _send(info, EvaluateQuality(tenant_id=tenant_id, version_id=version_id))
        return Report(version_id=str(payload["version_id"]), payload=json_scalar(payload))


schema = strawberry.Schema(query=Query, mutation=Mutation, extensions=[DomainErrorExtension])

__all__ = ["DomainErrorExtension", "Mutation", "Query", "schema"]
