"""Domain events - the write side of CQRS and the Kafka contract.

Events are immutable, self-describing, and carry a `correlation_id` so one
GraphQL mutation can be traced through Kafka into the projection. `topic` and
`partition_key` live on the event rather than the publisher, so per-tenant
ordering is guaranteed by construction: every event about one tenant hashes to
the same partition and is therefore consumed in order. That matters here more
than usual - `TaxonomyPromoted` arriving before `EvolutionComputed` would leave
the read model projecting assignments against a taxonomy it has not yet seen.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import ClassVar

from .errors import ValidationError


class EventType(str, Enum):
    FEEDBACK_INGESTED = "feedback.ingested"
    REASONS_MINED = "reasons.mined"
    CLUSTERING_COMPLETED = "clustering.completed"
    LABELS_INDUCED = "labels.induced"
    TAXONOMY_PROPOSED = "taxonomy.proposed"
    EVOLUTION_COMPUTED = "evolution.computed"
    QUALITY_EVALUATED = "quality.evaluated"
    TAXONOMY_PROMOTED = "taxonomy.promoted"
    TAXONOMY_REJECTED = "taxonomy.rejected"
    OVERRIDE_APPLIED = "override.applied"
    ASSIGNMENTS_PROJECTED = "assignments.projected"


def _now() -> datetime:
    return datetime.now(UTC)


def new_id() -> str:
    return str(uuid.uuid4())


@dataclass(frozen=True, slots=True)
class DomainEvent:
    """Envelope. Subclassing is unnecessary: the payload carries the variation."""

    TOPIC: ClassVar[str] = "taxonomyforge.events"

    type: EventType
    tenant_id: str
    payload: dict[str, object] = field(default_factory=dict)
    event_id: str = field(default_factory=new_id)
    correlation_id: str = field(default_factory=new_id)
    occurred_at: datetime = field(default_factory=_now)
    version: int = 1

    def __post_init__(self) -> None:
        if not self.tenant_id:
            raise ValidationError("tenant_id must not be empty")
        if self.version < 1:
            raise ValidationError("version must be >= 1")

    @property
    def topic(self) -> str:
        return self.TOPIC

    @property
    def partition_key(self) -> str:
        """Per-tenant ordering: every event for one tenant lands on one partition."""
        return self.tenant_id

    def as_dict(self) -> dict[str, object]:
        return {
            "event_id": self.event_id,
            "type": self.type.value,
            "tenant_id": self.tenant_id,
            "correlation_id": self.correlation_id,
            "occurred_at": self.occurred_at.isoformat(),
            "version": self.version,
            "payload": self.payload,
        }

    def to_json(self) -> str:
        return json.dumps(self.as_dict(), default=str, sort_keys=True)

    @classmethod
    def from_json(cls, raw: str | bytes) -> DomainEvent:
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValidationError("event payload is not valid JSON") from exc
        if not isinstance(body, dict):
            raise ValidationError("event payload must be a JSON object")
        try:
            event_type = EventType(str(body["type"]))
        except (KeyError, ValueError) as exc:
            raise ValidationError("event payload has an unknown type", details={"type": body.get("type")}) from exc
        occurred = body.get("occurred_at")
        return cls(
            type=event_type,
            tenant_id=str(body.get("tenant_id") or ""),
            payload=dict(body.get("payload") or {}),
            event_id=str(body.get("event_id") or new_id()),
            correlation_id=str(body.get("correlation_id") or new_id()),
            occurred_at=datetime.fromisoformat(str(occurred)) if occurred else _now(),
            version=int(body.get("version") or 1),
        )


def _event(
    event_type: EventType, tenant_id: str, payload: dict[str, object], correlation_id: str | None
) -> DomainEvent:
    return DomainEvent(
        type=event_type,
        tenant_id=tenant_id,
        payload=payload,
        correlation_id=correlation_id or new_id(),
    )


def feedback_ingested(tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.FEEDBACK_INGESTED, tenant_id, summary, correlation_id)


def reasons_mined(tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.REASONS_MINED, tenant_id, summary, correlation_id)


def clustering_completed(
    tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None
) -> DomainEvent:
    return _event(EventType.CLUSTERING_COMPLETED, tenant_id, summary, correlation_id)


def labels_induced(tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.LABELS_INDUCED, tenant_id, summary, correlation_id)


def taxonomy_proposed(tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.TAXONOMY_PROPOSED, tenant_id, summary, correlation_id)


def evolution_computed(tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.EVOLUTION_COMPUTED, tenant_id, summary, correlation_id)


def quality_evaluated(tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.QUALITY_EVALUATED, tenant_id, summary, correlation_id)


def taxonomy_promoted(tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.TAXONOMY_PROMOTED, tenant_id, summary, correlation_id)


def taxonomy_rejected(tenant_id: str, reason: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.TAXONOMY_REJECTED, tenant_id, reason, correlation_id)


def override_applied(tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None) -> DomainEvent:
    return _event(EventType.OVERRIDE_APPLIED, tenant_id, summary, correlation_id)


def assignments_projected(
    tenant_id: str, summary: dict[str, object], *, correlation_id: str | None = None
) -> DomainEvent:
    return _event(EventType.ASSIGNMENTS_PROJECTED, tenant_id, summary, correlation_id)
