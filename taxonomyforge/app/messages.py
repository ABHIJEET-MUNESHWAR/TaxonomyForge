"""Messages, the mediator, and the induction saga.

Why a mediator
--------------
Every use case enters through one `Mediator.send(message)` call, so the things
that must happen on *every* use case - a tracing span, a latency histogram, an
error counter, a correlation id - are written once as middleware instead of
copy-pasted into thirty handlers and forgotten in the thirty-first. Messages are
frozen dataclasses that validate in `__post_init__`, which means an invalid
command cannot even be constructed, let alone dispatched.

Why a saga
----------
Inducing a taxonomy is ten steps, several of them slow and at least one of them
(the LLM labeller) unreliable. There is no distributed transaction to roll back
into, so the pipeline is a saga: an ordered list of steps, each with an explicit
compensation, plus a log of what actually ran. If `QUALITY_GATE` fails at step 9,
the compensations for steps 1-8 run in reverse and the tenant is left exactly
where they started - with their previous promoted taxonomy still serving traffic.

The critical ordering constraint is `EVOLVE` before `REAPPLY_OVERRIDES` before
`CLASSIFY`: ids must be stabilised before the human's decisions are replayed onto
them, and both must happen before any record is assigned, or the assignments
would reference ids that the next step is about to change.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Generic, TypeVar

from ..domain.errors import ValidationError
from ..domain.model import SourceKind

TResult = TypeVar("TResult")


@dataclass(frozen=True, slots=True)
class Message(Generic[TResult]):
    """Marker base. The type parameter is what `send` gives back."""


# ------------------------------------------------------------------ commands #


@dataclass(frozen=True, slots=True)
class FeedbackInput:
    """One inbound record, before it becomes a domain object."""

    external_id: str
    text: str
    source: str = "support_ticket"
    created_at: datetime | None = None
    language: str = "en"
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.external_id.strip():
            raise ValidationError("external_id must not be blank")
        if not self.text.strip():
            raise ValidationError("text must not be blank")
        SourceKind.parse(self.source)


@dataclass(frozen=True, slots=True)
class IngestFeedback(Message[dict]):
    tenant_id: str
    records: tuple[FeedbackInput, ...]
    idempotency_key: str = ""

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        if not self.records:
            raise ValidationError("ingest needs at least one record")
        if len({record.external_id for record in self.records}) != len(self.records):
            raise ValidationError("external ids must be unique within one batch")


@dataclass(frozen=True, slots=True)
class MineReasons(Message[dict]):
    tenant_id: str
    limit: int = 5_000

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_positive("limit", self.limit)


@dataclass(frozen=True, slots=True)
class InduceTaxonomy(Message[dict]):
    tenant_id: str
    k_min: int | None = None
    k_max: int | None = None
    auto_promote: bool = False
    idempotency_key: str = ""

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        if self.k_min is not None and self.k_min < 1:
            raise ValidationError("k_min must be >= 1")
        if self.k_min is not None and self.k_max is not None and self.k_max < self.k_min:
            raise ValidationError("k_max must be >= k_min")


@dataclass(frozen=True, slots=True)
class PromoteVersion(Message[dict]):
    tenant_id: str
    version_id: str
    force: bool = False

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_text("version_id", self.version_id)


@dataclass(frozen=True, slots=True)
class RejectVersion(Message[dict]):
    tenant_id: str
    version_id: str
    reason: str = ""

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_text("version_id", self.version_id)


@dataclass(frozen=True, slots=True)
class ApplyOverride(Message[dict]):
    tenant_id: str
    kind: str
    node_ids: tuple[str, ...] = ()
    record_id: str | None = None
    label: str = ""
    labels: tuple[str, ...] = ()
    author: str = "analyst"
    note: str = ""

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_text("kind", self.kind)


@dataclass(frozen=True, slots=True)
class ClassifyBatch(Message[dict]):
    tenant_id: str
    texts: tuple[str, ...]
    version_id: str | None = None

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        if not self.texts:
            raise ValidationError("classify needs at least one text")
        if any(not text.strip() for text in self.texts):
            raise ValidationError("classify texts must not be blank")


@dataclass(frozen=True, slots=True)
class RegisterGoldenLabels(Message[dict]):
    tenant_id: str
    labels: Mapping[str, str]

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        if not self.labels:
            raise ValidationError("at least one golden label is required")


@dataclass(frozen=True, slots=True)
class EvaluateQuality(Message[dict]):
    tenant_id: str
    version_id: str | None = None

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)


# ------------------------------------------------------------------- queries #


@dataclass(frozen=True, slots=True)
class GetVersion(Message[dict]):
    tenant_id: str
    version_id: str | None = None

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)


@dataclass(frozen=True, slots=True)
class ListVersions(Message[list]):
    tenant_id: str
    limit: int = 20

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_positive("limit", self.limit)


@dataclass(frozen=True, slots=True)
class GetNode(Message[dict]):
    tenant_id: str
    node_id: str
    version_id: str | None = None

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_text("node_id", self.node_id)


@dataclass(frozen=True, slots=True)
class TopThemes(Message[list]):
    tenant_id: str
    limit: int = 10

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_positive("limit", self.limit)


@dataclass(frozen=True, slots=True)
class ThemeTrend(Message[list]):
    tenant_id: str
    node_id: str
    buckets: int = 6

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_text("node_id", self.node_id)
        _require_positive("buckets", self.buckets)


@dataclass(frozen=True, slots=True)
class RecordAssignments(Message[list]):
    tenant_id: str
    record_id: str

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)
        _require_text("record_id", self.record_id)


@dataclass(frozen=True, slots=True)
class EvolutionReport(Message[dict]):
    tenant_id: str
    version_id: str | None = None

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)


@dataclass(frozen=True, slots=True)
class QualityReportQuery(Message[dict]):
    tenant_id: str
    version_id: str | None = None

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)


@dataclass(frozen=True, slots=True)
class StabilityReportQuery(Message[dict]):
    tenant_id: str
    version_id: str | None = None

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)


@dataclass(frozen=True, slots=True)
class ListOverrides(Message[list]):
    tenant_id: str

    def __post_init__(self) -> None:
        _require_tenant(self.tenant_id)


@dataclass(frozen=True, slots=True)
class HealthQuery(Message[dict]):
    """No fields: health is about the process, not about a tenant."""


def _require_tenant(value: str) -> None:
    if not value or not value.strip():
        raise ValidationError("tenant_id must not be blank")


def _require_text(name: str, value: str) -> None:
    if not value or not value.strip():
        raise ValidationError(f"{name} must not be blank")


def _require_positive(name: str, value: int) -> None:
    if value < 1:
        raise ValidationError(f"{name} must be >= 1")


# ------------------------------------------------------------------ mediator #

Handler = Callable[[Any], Awaitable[Any]]
Next = Callable[[Any], Awaitable[Any]]
Middleware = Callable[[Any, Next], Awaitable[Any]]


class Mediator:
    """Message type -> handler, with a middleware chain around every dispatch."""

    __slots__ = ("_handlers", "_middleware")

    def __init__(self) -> None:
        self._handlers: dict[type, Handler] = {}
        self._middleware: list[Middleware] = []

    def register(self, message_type: type, handler: Handler) -> Mediator:
        if message_type in self._handlers:
            raise ValidationError(f"handler already registered for {message_type.__name__}")
        self._handlers[message_type] = handler
        return self

    def use(self, middleware: Middleware) -> Mediator:
        self._middleware.append(middleware)
        return self

    def registered(self) -> tuple[str, ...]:
        return tuple(sorted(message_type.__name__ for message_type in self._handlers))

    async def send(self, message: Message[TResult]) -> TResult:
        handler = self._handlers.get(type(message))
        if handler is None:
            raise ValidationError(f"no handler registered for {type(message).__name__}")
        chain: Next = handler
        # Reversed so the first registered middleware is the outermost wrapper -
        # the order a reader expects from a list of decorators.
        for middleware in reversed(self._middleware):
            chain = _wrap(middleware, chain)
        return await chain(message)


def _wrap(middleware: Middleware, nxt: Next) -> Next:
    async def invoke(message: Any) -> Any:
        return await middleware(message, nxt)

    return invoke


# ---------------------------------------------------------------------- saga #


class SagaStep(str, Enum):
    """The induction pipeline, in the only order that is correct."""

    MINE_REASONS = "mine_reasons"
    EMBED = "embed"
    CLUSTER = "cluster"
    INDUCE_LABELS = "induce_labels"
    EVOLVE = "evolve"
    REAPPLY_OVERRIDES = "reapply_overrides"
    CLASSIFY = "classify"
    CALIBRATE = "calibrate"
    QUALITY_GATE = "quality_gate"
    PROMOTE = "promote"


SAGA_ORDER: tuple[SagaStep, ...] = tuple(SagaStep)


class StepOutcome(str, Enum):
    OK = "ok"
    FAILED = "failed"
    COMPENSATED = "compensated"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class StepRecord:
    """What one step did, how long it took, and whether it was undone."""

    step: SagaStep
    outcome: StepOutcome
    duration_ms: float
    detail: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "step": self.step.value,
            "outcome": self.outcome.value,
            "duration_ms": round(self.duration_ms, 3),
            "detail": self.detail,
        }


@dataclass(slots=True)
class SagaLog:
    """The audit trail. Mutable because it *is* the record of what happened."""

    records: list[StepRecord] = field(default_factory=list)

    def add(self, step: SagaStep, outcome: StepOutcome, duration_ms: float, **detail: object) -> None:
        self.records.append(StepRecord(step=step, outcome=outcome, duration_ms=duration_ms, detail=dict(detail)))

    @property
    def completed(self) -> tuple[SagaStep, ...]:
        return tuple(record.step for record in self.records if record.outcome is StepOutcome.OK)

    @property
    def failed(self) -> SagaStep | None:
        for record in self.records:
            if record.outcome is StepOutcome.FAILED:
                return record.step
        return None

    @property
    def total_ms(self) -> float:
        return sum(record.duration_ms for record in self.records)

    def as_dict(self) -> dict[str, object]:
        return {
            "steps": [record.as_dict() for record in self.records],
            "completed": [step.value for step in self.completed],
            "failed": self.failed.value if self.failed else None,
            "total_ms": round(self.total_ms, 3),
        }


StepFn = Callable[[dict], Awaitable[dict]]
CompensationFn = Callable[[dict], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class SagaStepSpec:
    """One step plus the action that undoes it."""

    step: SagaStep
    run: StepFn
    compensate: CompensationFn | None = None


class InduceTaxonomySaga:
    """Runs the induction steps, compensating in reverse on any failure.

    A compensation that itself fails is recorded and then swallowed. The original
    exception is what the caller needs to see; losing it behind a secondary
    failure during cleanup would make the real problem undebuggable.
    """

    __slots__ = ("_steps", "log")

    def __init__(self, steps: Sequence[SagaStepSpec]) -> None:
        if not steps:
            raise ValidationError("a saga needs at least one step")
        order = [spec.step for spec in steps]
        if len(set(order)) != len(order):
            raise ValidationError("saga steps must be unique")
        expected = [step for step in SAGA_ORDER if step in set(order)]
        if order != expected:
            raise ValidationError(
                "saga steps must follow the canonical order",
            )
        self._steps = tuple(steps)
        self.log = SagaLog()

    @property
    def steps(self) -> tuple[SagaStep, ...]:
        return tuple(spec.step for spec in self._steps)

    async def run(self, context: dict) -> dict:
        state = dict(context)
        done: list[SagaStepSpec] = []
        for spec in self._steps:
            started = time.perf_counter()
            try:
                produced = await spec.run(state)
            except Exception as exc:
                self.log.add(
                    spec.step,
                    StepOutcome.FAILED,
                    (time.perf_counter() - started) * 1000.0,
                    error=type(exc).__name__,
                    message=str(exc),
                )
                await self._compensate(done, state)
                raise
            state.update(produced or {})
            self.log.add(spec.step, StepOutcome.OK, (time.perf_counter() - started) * 1000.0)
            done.append(spec)
        return state

    async def _compensate(self, done: Sequence[SagaStepSpec], state: dict) -> None:
        for spec in reversed(done):
            if spec.compensate is None:
                self.log.add(spec.step, StepOutcome.SKIPPED, 0.0, reason="no compensation")
                continue
            started = time.perf_counter()
            try:
                await spec.compensate(state)
                self.log.add(spec.step, StepOutcome.COMPENSATED, (time.perf_counter() - started) * 1000.0)
            except Exception as exc:  # noqa: BLE001 - cleanup must never mask the cause
                self.log.add(
                    spec.step,
                    StepOutcome.SKIPPED,
                    (time.perf_counter() - started) * 1000.0,
                    error=type(exc).__name__,
                    message=str(exc),
                )
