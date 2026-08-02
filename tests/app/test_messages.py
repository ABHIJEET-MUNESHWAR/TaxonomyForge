"""Messages, mediator and saga mechanics.

These tests are deliberately free of any service: the mediator and the saga are
generic machinery, and testing them through a real induction would hide their
behaviour behind four numeric kernels. The induction itself is covered in
`test_service.py`.
"""

from __future__ import annotations

import pytest

from taxonomyforge.app.messages import (
    SAGA_ORDER,
    ApplyOverride,
    ClassifyBatch,
    FeedbackInput,
    GetNode,
    HealthQuery,
    InduceTaxonomy,
    InduceTaxonomySaga,
    IngestFeedback,
    ListVersions,
    Mediator,
    Message,
    MineReasons,
    PromoteVersion,
    RecordAssignments,
    RegisterGoldenLabels,
    RejectVersion,
    SagaLog,
    SagaStep,
    SagaStepSpec,
    StepOutcome,
    ThemeTrend,
    TopThemes,
)
from taxonomyforge.domain.errors import ValidationError


class TestFeedbackInput:
    def test_a_valid_record_is_accepted(self) -> None:
        record = FeedbackInput(external_id="a-1", text="the export fails")
        assert record.source == "support_ticket"
        assert record.language == "en"

    @pytest.mark.parametrize("external_id", ["", "   "])
    def test_a_blank_external_id_is_refused(self, external_id: str) -> None:
        with pytest.raises(ValidationError):
            FeedbackInput(external_id=external_id, text="something")

    @pytest.mark.parametrize("text", ["", "\t\n "])
    def test_blank_text_is_refused(self, text: str) -> None:
        with pytest.raises(ValidationError):
            FeedbackInput(external_id="a-1", text=text)

    def test_an_unknown_source_is_refused_at_construction(self) -> None:
        with pytest.raises(Exception, match="source|Source"):
            FeedbackInput(external_id="a-1", text="hello", source="carrier pigeon")


class TestCommandValidation:
    def test_ingest_needs_records(self) -> None:
        with pytest.raises(ValidationError, match="at least one record"):
            IngestFeedback(tenant_id="acme", records=())

    def test_ingest_refuses_duplicate_external_ids_in_one_batch(self) -> None:
        duplicate = (FeedbackInput("a-1", "one"), FeedbackInput("a-1", "two"))
        with pytest.raises(ValidationError, match="unique"):
            IngestFeedback(tenant_id="acme", records=duplicate)

    def test_ingest_accepts_a_clean_batch(self) -> None:
        command = IngestFeedback(tenant_id="acme", records=(FeedbackInput("a-1", "one"),))
        assert command.idempotency_key == ""

    @pytest.mark.parametrize("tenant", ["", "  "])
    def test_every_tenant_scoped_message_refuses_a_blank_tenant(self, tenant: str) -> None:
        with pytest.raises(ValidationError, match="tenant_id"):
            MineReasons(tenant_id=tenant)

    def test_mine_reasons_refuses_a_non_positive_limit(self) -> None:
        with pytest.raises(ValidationError, match="limit"):
            MineReasons(tenant_id="acme", limit=0)

    def test_induce_refuses_a_k_min_below_one(self) -> None:
        with pytest.raises(ValidationError, match="k_min"):
            InduceTaxonomy(tenant_id="acme", k_min=0)

    def test_induce_refuses_an_inverted_k_range(self) -> None:
        with pytest.raises(ValidationError, match="k_max"):
            InduceTaxonomy(tenant_id="acme", k_min=8, k_max=3)

    def test_induce_accepts_an_open_ended_range(self) -> None:
        assert InduceTaxonomy(tenant_id="acme").k_min is None

    def test_promote_needs_a_version_id(self) -> None:
        with pytest.raises(ValidationError, match="version_id"):
            PromoteVersion(tenant_id="acme", version_id=" ")

    def test_reject_needs_a_version_id(self) -> None:
        with pytest.raises(ValidationError, match="version_id"):
            RejectVersion(tenant_id="acme", version_id="")

    def test_apply_override_needs_a_kind(self) -> None:
        with pytest.raises(ValidationError, match="kind"):
            ApplyOverride(tenant_id="acme", kind="")

    def test_classify_needs_at_least_one_text(self) -> None:
        with pytest.raises(ValidationError, match="at least one text"):
            ClassifyBatch(tenant_id="acme", texts=())

    def test_classify_refuses_a_blank_text(self) -> None:
        with pytest.raises(ValidationError, match="must not be blank"):
            ClassifyBatch(tenant_id="acme", texts=("real", "   "))

    def test_golden_labels_cannot_be_empty(self) -> None:
        with pytest.raises(ValidationError, match="golden label"):
            RegisterGoldenLabels(tenant_id="acme", labels={})

    def test_get_node_needs_a_node_id(self) -> None:
        with pytest.raises(ValidationError, match="node_id"):
            GetNode(tenant_id="acme", node_id="")

    def test_theme_trend_needs_positive_buckets(self) -> None:
        with pytest.raises(ValidationError, match="buckets"):
            ThemeTrend(tenant_id="acme", node_id="n1", buckets=0)

    def test_record_assignments_needs_a_record_id(self) -> None:
        with pytest.raises(ValidationError, match="record_id"):
            RecordAssignments(tenant_id="acme", record_id="")

    def test_paged_queries_refuse_a_zero_limit(self) -> None:
        with pytest.raises(ValidationError, match="limit"):
            ListVersions(tenant_id="acme", limit=0)
        with pytest.raises(ValidationError, match="limit"):
            TopThemes(tenant_id="acme", limit=-1)

    def test_health_is_not_tenant_scoped(self) -> None:
        assert isinstance(HealthQuery(), Message)

    def test_messages_are_frozen(self) -> None:
        command = MineReasons(tenant_id="acme")
        with pytest.raises(Exception, match="cannot assign"):
            command.tenant_id = "other"  # type: ignore[misc]


class TestMediator:
    async def test_it_dispatches_to_the_registered_handler(self) -> None:
        mediator = Mediator()

        async def handle(message: MineReasons) -> dict:
            return {"tenant": message.tenant_id}

        mediator.register(MineReasons, handle)
        assert await mediator.send(MineReasons(tenant_id="acme")) == {"tenant": "acme"}

    async def test_an_unregistered_message_is_a_validation_error(self) -> None:
        with pytest.raises(ValidationError, match="no handler"):
            await Mediator().send(HealthQuery())

    def test_registering_the_same_type_twice_is_refused(self) -> None:
        async def handle(_message: object) -> dict:
            return {}

        mediator = Mediator().register(HealthQuery, handle)
        with pytest.raises(ValidationError, match="already registered"):
            mediator.register(HealthQuery, handle)

    def test_register_and_use_are_chainable(self) -> None:
        async def handle(_message: object) -> dict:
            return {}

        async def noop(message: object, nxt) -> object:  # noqa: ANN001
            return await nxt(message)

        mediator = Mediator().use(noop).register(HealthQuery, handle)
        assert mediator.registered() == ("HealthQuery",)

    async def test_middleware_runs_outermost_first(self) -> None:
        """First registered wraps second, which wraps the handler."""
        order: list[str] = []
        mediator = Mediator()

        def recorder(name: str):
            async def middleware(message: object, nxt) -> object:  # noqa: ANN001
                order.append(f"{name}:before")
                result = await nxt(message)
                order.append(f"{name}:after")
                return result

            return middleware

        async def handle(_message: object) -> str:
            order.append("handler")
            return "done"

        mediator.use(recorder("outer")).use(recorder("inner")).register(HealthQuery, handle)
        assert await mediator.send(HealthQuery()) == "done"
        assert order == ["outer:before", "inner:before", "handler", "inner:after", "outer:after"]

    async def test_middleware_can_short_circuit_without_calling_the_handler(self) -> None:
        called = False

        async def handle(_message: object) -> str:
            nonlocal called
            called = True
            return "handler"

        async def block(_message: object, _nxt) -> str:  # noqa: ANN001
            return "blocked"

        mediator = Mediator().use(block).register(HealthQuery, handle)
        assert await mediator.send(HealthQuery()) == "blocked"
        assert called is False

    async def test_an_exception_from_the_handler_reaches_the_caller(self) -> None:
        async def handle(_message: object) -> None:
            raise ValidationError("boom")

        mediator = Mediator().register(HealthQuery, handle)
        with pytest.raises(ValidationError, match="boom"):
            await mediator.send(HealthQuery())


def _step(name: SagaStep, produced: dict | None = None, *, fail: bool = False):
    async def run(_state: dict) -> dict:
        if fail:
            raise RuntimeError(f"{name.value} exploded")
        return produced or {name.value: True}

    return run


class TestSagaConstruction:
    def test_a_saga_needs_at_least_one_step(self) -> None:
        with pytest.raises(ValidationError, match="at least one step"):
            InduceTaxonomySaga([])

    def test_duplicate_steps_are_refused(self) -> None:
        spec = SagaStepSpec(SagaStep.EMBED, _step(SagaStep.EMBED))
        with pytest.raises(ValidationError, match="unique"):
            InduceTaxonomySaga([spec, spec])

    def test_steps_out_of_canonical_order_are_refused(self) -> None:
        """`EVOLVE` before `CLUSTER` would stabilise ids that do not exist yet."""
        with pytest.raises(ValidationError, match="canonical order"):
            InduceTaxonomySaga(
                [
                    SagaStepSpec(SagaStep.EVOLVE, _step(SagaStep.EVOLVE)),
                    SagaStepSpec(SagaStep.CLUSTER, _step(SagaStep.CLUSTER)),
                ]
            )

    def test_a_subset_of_steps_in_order_is_allowed(self) -> None:
        saga = InduceTaxonomySaga(
            [
                SagaStepSpec(SagaStep.EMBED, _step(SagaStep.EMBED)),
                SagaStepSpec(SagaStep.PROMOTE, _step(SagaStep.PROMOTE)),
            ]
        )
        assert saga.steps == (SagaStep.EMBED, SagaStep.PROMOTE)

    def test_the_canonical_order_puts_evolution_before_overrides_before_classify(self) -> None:
        order = list(SAGA_ORDER)
        assert order.index(SagaStep.EVOLVE) < order.index(SagaStep.REAPPLY_OVERRIDES)
        assert order.index(SagaStep.REAPPLY_OVERRIDES) < order.index(SagaStep.CLASSIFY)
        assert order[-1] is SagaStep.PROMOTE


class TestSagaExecution:
    async def test_state_flows_from_each_step_to_the_next(self) -> None:
        async def first(_state: dict) -> dict:
            return {"value": 1}

        async def second(state: dict) -> dict:
            return {"value": state["value"] + 1}

        saga = InduceTaxonomySaga([SagaStepSpec(SagaStep.EMBED, first), SagaStepSpec(SagaStep.CLUSTER, second)])
        final = await saga.run({"seed": True})
        assert final["value"] == 2
        assert final["seed"] is True

    async def test_the_input_context_is_not_mutated(self) -> None:
        context = {"seed": True}
        saga = InduceTaxonomySaga([SagaStepSpec(SagaStep.EMBED, _step(SagaStep.EMBED))])
        await saga.run(context)
        assert context == {"seed": True}

    async def test_a_step_returning_nothing_is_allowed(self) -> None:
        async def silent(_state: dict) -> dict:
            return {}

        saga = InduceTaxonomySaga([SagaStepSpec(SagaStep.EMBED, silent)])
        assert await saga.run({}) == {}

    async def test_compensations_run_in_reverse_order(self) -> None:
        undone: list[str] = []

        def undo(name: str):
            async def compensate(_state: dict) -> None:
                undone.append(name)

            return compensate

        saga = InduceTaxonomySaga(
            [
                SagaStepSpec(SagaStep.EMBED, _step(SagaStep.EMBED), undo("embed")),
                SagaStepSpec(SagaStep.CLUSTER, _step(SagaStep.CLUSTER), undo("cluster")),
                SagaStepSpec(SagaStep.PROMOTE, _step(SagaStep.PROMOTE, fail=True)),
            ]
        )
        with pytest.raises(RuntimeError, match="promote exploded"):
            await saga.run({})
        assert undone == ["cluster", "embed"]

    async def test_a_step_without_a_compensation_is_logged_as_skipped(self) -> None:
        saga = InduceTaxonomySaga(
            [
                SagaStepSpec(SagaStep.EMBED, _step(SagaStep.EMBED)),
                SagaStepSpec(SagaStep.CLUSTER, _step(SagaStep.CLUSTER, fail=True)),
            ]
        )
        with pytest.raises(RuntimeError):
            await saga.run({})
        outcomes = {record.step: record.outcome for record in saga.log.records}
        assert outcomes[SagaStep.CLUSTER] is StepOutcome.FAILED
        assert outcomes[SagaStep.EMBED] is StepOutcome.SKIPPED

    async def test_a_failing_compensation_never_masks_the_original_error(self) -> None:
        async def broken_undo(_state: dict) -> None:
            raise OSError("cleanup also failed")

        saga = InduceTaxonomySaga(
            [
                SagaStepSpec(SagaStep.EMBED, _step(SagaStep.EMBED), broken_undo),
                SagaStepSpec(SagaStep.CLUSTER, _step(SagaStep.CLUSTER, fail=True)),
            ]
        )
        with pytest.raises(RuntimeError, match="cluster exploded"):
            await saga.run({})
        embed = [record for record in saga.log.records if record.step is SagaStep.EMBED][-1]
        assert embed.outcome is StepOutcome.SKIPPED
        assert embed.detail["error"] == "OSError"

    async def test_the_log_records_every_step_that_succeeded(self) -> None:
        saga = InduceTaxonomySaga(
            [
                SagaStepSpec(SagaStep.EMBED, _step(SagaStep.EMBED)),
                SagaStepSpec(SagaStep.CLUSTER, _step(SagaStep.CLUSTER)),
            ]
        )
        await saga.run({})
        assert saga.log.completed == (SagaStep.EMBED, SagaStep.CLUSTER)
        assert saga.log.failed is None
        assert saga.log.total_ms >= 0.0

    async def test_the_log_names_the_step_that_failed(self) -> None:
        saga = InduceTaxonomySaga([SagaStepSpec(SagaStep.EMBED, _step(SagaStep.EMBED, fail=True))])
        with pytest.raises(RuntimeError):
            await saga.run({})
        assert saga.log.failed is SagaStep.EMBED
        payload = saga.log.as_dict()
        assert payload["failed"] == "embed"
        assert payload["completed"] == []
        assert payload["steps"][0]["detail"]["error"] == "RuntimeError"


class TestSagaLog:
    def test_an_empty_log_is_serialisable(self) -> None:
        assert SagaLog().as_dict() == {"steps": [], "completed": [], "failed": None, "total_ms": 0.0}

    def test_durations_are_rounded_for_readability(self) -> None:
        log = SagaLog()
        log.add(SagaStep.EMBED, StepOutcome.OK, 1.23456789)
        assert log.as_dict()["steps"][0]["duration_ms"] == 1.235

    def test_detail_is_carried_through(self) -> None:
        log = SagaLog()
        log.add(SagaStep.PROMOTE, StepOutcome.FAILED, 0.0, error="Boom", message="no")
        assert log.records[0].detail == {"error": "Boom", "message": "no"}
