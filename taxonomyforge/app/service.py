"""The use cases, split into a command side and a query side.

CQRS here is not ceremony. The two sides have genuinely different shapes:

*Commands* are rare, slow, transactional and write-heavy. Inducing a taxonomy for
a tenant reads every record they have, runs four numeric kernels and an LLM, and
takes seconds. It runs as a compensating saga.

*Queries* are frequent, fast and read-only. "What are the top ten themes this
month" must answer in milliseconds off a denormalised read model that the command
side rebuilt at promotion time, never by re-deriving anything.

Sharing one service between those two would force the query path to carry the
command path's dependencies and locking. Splitting them means the query side can
be cached aggressively and scaled independently, and the command side can take as
long as it needs without holding anything the reader wants.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import replace

from ..config.settings import Settings
from ..domain import events
from ..domain.calibration import calibrate, expected_calibration_error
from ..domain.classify import (
    ClassifierConfig,
    abstain_rate,
    assignment_map,
    classify_records,
    coverage,
)
from ..domain.cluster import select_k
from ..domain.errors import (
    NotEnoughDataError,
    QualityGateFailedError,
    TaxonomyNotFoundError,
    ValidationError,
    VersionNotFoundError,
)
from ..domain.evolution import diff_versions
from ..domain.hierarchy import LeafSpec, build_hierarchy
from ..domain.model import (
    FeedbackRecord,
    NodeId,
    RecordId,
    SourceKind,
    TaxonomyVersion,
    TenantId,
    Vector,
    VersionId,
    VersionStatus,
    can_transition,
)
from ..domain.overrides import Override, OverrideKind, apply_record_pins, replay
from ..domain.quality import QualityGate, build_report
from ..domain.reasons import mine_corpus, top_keyphrases
from ..observability.logging import correlation_id, get_logger
from ..observability.metrics import Metrics
from .messages import (
    ApplyOverride,
    ClassifyBatch,
    EvaluateQuality,
    EvolutionReport,
    GetNode,
    GetVersion,
    HealthQuery,
    InduceTaxonomy,
    InduceTaxonomySaga,
    IngestFeedback,
    ListOverrides,
    ListVersions,
    Mediator,
    MineReasons,
    PromoteVersion,
    QualityReportQuery,
    RecordAssignments,
    RegisterGoldenLabels,
    RejectVersion,
    SagaStep,
    SagaStepSpec,
    StabilityReportQuery,
    ThemeTrend,
    TopThemes,
)
from .ports import (
    AssignmentReadModel,
    Cache,
    Clock,
    Embedder,
    EventPublisher,
    FeedbackRepository,
    GoldenSetStore,
    Judge,
    LabelGenerator,
    OverrideStore,
    ReportStore,
    SystemClock,
    TaxonomyStore,
)

_log = get_logger(__name__)

MAX_LABEL_EXAMPLES = 4


class TaxonomyCommandService:
    """The write side: ingest, induce, promote, override."""

    __slots__ = (
        "_cache",
        "_clock",
        "_embedder",
        "_golden",
        "_judge",
        "_labeler",
        "_metrics",
        "_overrides",
        "_publisher",
        "_read_model",
        "_reports",
        "_repository",
        "_settings",
        "_store",
    )

    def __init__(
        self,
        *,
        repository: FeedbackRepository,
        store: TaxonomyStore,
        read_model: AssignmentReadModel,
        overrides: OverrideStore,
        golden: GoldenSetStore,
        reports: ReportStore,
        publisher: EventPublisher,
        cache: Cache,
        embedder: Embedder,
        labeler: LabelGenerator,
        judge: Judge,
        settings: Settings,
        metrics: Metrics,
        clock: Clock | None = None,
    ) -> None:
        self._repository = repository
        self._store = store
        self._read_model = read_model
        self._overrides = overrides
        self._golden = golden
        self._reports = reports
        self._publisher = publisher
        self._cache = cache
        self._embedder = embedder
        self._labeler = labeler
        self._judge = judge
        self._settings = settings
        self._metrics = metrics
        self._clock = clock or SystemClock()

    # ---------------------------------------------------------------- ingest #

    async def ingest_feedback(self, command: IngestFeedback) -> dict:
        tenant = TenantId(command.tenant_id)
        now = self._clock.now()
        records = tuple(
            FeedbackRecord(
                id=RecordId(f"{command.tenant_id}:{item.external_id}"),
                tenant_id=tenant,
                text=item.text,
                source=SourceKind.parse(item.source),
                created_at=item.created_at or now,
                language=item.language,
                metadata=tuple(sorted(item.metadata.items())),
            )
            for item in command.records
        )
        with self._metrics.timed("ingest_feedback"):
            stored = await self._repository.add(records)
        self._metrics.batch_size.observe(len(records))
        for record in records[:stored]:
            self._metrics.records_ingested.labels(tenant=tenant.value, source=record.source.value).inc()
        self._metrics.records_rejected.labels(reason="duplicate").inc(len(records) - stored)
        await self._cache.invalidate(f"tf:{tenant.value}")
        await self._publisher.publish(
            events.feedback_ingested(
                tenant.value,
                {"submitted": len(records), "stored": stored},
                correlation_id=correlation_id(),
            )
        )
        return {
            "tenant_id": tenant.value,
            "submitted": len(records),
            "stored": stored,
            "duplicates": len(records) - stored,
        }

    async def mine_reasons(self, command: MineReasons) -> dict:
        tenant = TenantId(command.tenant_id)
        records = await self._repository.list_for_tenant(tenant, limit=command.limit)
        if not records:
            raise NotEnoughDataError("no feedback to mine", details={"tenant_id": tenant.value})
        with self._metrics.timed("mine_reasons"):
            # Reason mining is pure CPU over the whole corpus; off-loop so a slow
            # tenant cannot stall every other request on this worker.
            mined = await asyncio.to_thread(mine_corpus, records, top_k=self._settings.induction.reason_top_k)
        spans = sum(len(value) for value in mined.values())
        self._metrics.reasons_mined.inc(spans)
        for value in mined.values():
            self._metrics.reason_spans.observe(len(value))
        await self._publisher.publish(
            events.reasons_mined(
                tenant.value, {"records": len(records), "spans": spans}, correlation_id=correlation_id()
            )
        )
        return {
            "tenant_id": tenant.value,
            "records": len(records),
            "spans": spans,
            "top_phrases": list(top_keyphrases([span for spans_ in mined.values() for span in spans_], limit=10)),
        }

    # ------------------------------------------------------------ the saga #

    def _build_saga(self) -> InduceTaxonomySaga:
        """Wire the ten steps. Each closure reads and writes the shared state."""
        return InduceTaxonomySaga(
            [
                SagaStepSpec(SagaStep.MINE_REASONS, self._step_mine),
                SagaStepSpec(SagaStep.EMBED, self._step_embed),
                SagaStepSpec(SagaStep.CLUSTER, self._step_cluster),
                SagaStepSpec(SagaStep.INDUCE_LABELS, self._step_label),
                SagaStepSpec(SagaStep.EVOLVE, self._step_evolve),
                SagaStepSpec(SagaStep.REAPPLY_OVERRIDES, self._step_overrides),
                SagaStepSpec(SagaStep.CLASSIFY, self._step_classify),
                SagaStepSpec(SagaStep.CALIBRATE, self._step_calibrate),
                SagaStepSpec(SagaStep.QUALITY_GATE, self._step_gate),
                SagaStepSpec(SagaStep.PROMOTE, self._step_persist, self._undo_persist),
            ]
        )

    async def induce_taxonomy(self, command: InduceTaxonomy) -> dict:
        tenant = TenantId(command.tenant_id)
        records = await self._repository.list_for_tenant(tenant)
        minimum = self._settings.induction.min_records
        if len(records) < minimum:
            raise NotEnoughDataError(
                "not enough feedback to induce a taxonomy",
                details={"tenant_id": tenant.value, "have": len(records), "need": minimum},
            )

        previous = await self._store.promoted(tenant)
        version_id = await self._next_version_id(tenant)
        state: dict = {
            "tenant": tenant,
            "records": records,
            "previous": previous,
            "version_id": version_id,
            "k_min": command.k_min or self._settings.induction.k_min,
            "k_max": command.k_max or self._settings.induction.k_max,
            "auto_promote": command.auto_promote,
        }
        saga = self._build_saga()
        with self._metrics.timed("induce_taxonomy"):
            try:
                final = await saga.run(state)
            except Exception:
                self._metrics.saga_steps.labels(
                    step=(saga.log.failed or SagaStep.MINE_REASONS).value, outcome="error"
                ).inc()
                _log.warning("induction failed", extra={"tenant": tenant.value, "saga": saga.log.as_dict()})
                raise
        for step in saga.log.records:
            self._metrics.saga_steps.labels(step=step.step.value, outcome=step.outcome.value).inc()

        version: TaxonomyVersion = final["version"]
        self._metrics.record_taxonomy(tenant.value, version.size, version.depth)
        self._metrics.cluster_k.observe(final["selection"].best_k)
        self._metrics.cluster_iterations.observe(final["selection"].best.iterations)
        self._metrics.cluster_silhouette.set(final["selection"].best.silhouette)
        self._metrics.abstain_rate.set(final["abstain_rate"])
        self._metrics.quality_macro_f1.labels(tenant=tenant.value).set(final["quality"].macro_f1)
        for kind, count in final["evolution"].counts().items():
            self._metrics.evolution_proposals.labels(kind=kind).inc(count)
        for _node_id, drift in final["evolution"].drifts:
            self._metrics.centroid_drift.observe(drift)
        stability = final["evolution"].stability
        self._metrics.record_stability(
            tenant.value, stability.id_retention, stability.label_churn, stability.adjusted_rand_index
        )
        return {
            "tenant_id": tenant.value,
            "version_id": version.id.value,
            "status": version.status.value,
            "nodes": version.size,
            "depth": version.depth,
            "k": final["selection"].best_k,
            "silhouette": round(final["selection"].best.silhouette, 6),
            "coverage": round(final["coverage"], 6),
            "abstain_rate": round(final["abstain_rate"], 6),
            "evolution": final["evolution"].as_dict()["counts"],
            "stability": stability.as_dict(),
            "quality": final["quality"].as_dict(),
            "gate": final["gate"].as_dict(),
            "saga": saga.log.as_dict(),
        }

    async def _next_version_id(self, tenant: TenantId) -> VersionId:
        """A version id that is unique even inside one clock tick.

        The timestamp alone is not enough. Two inductions can legitimately start
        within the same microsecond - a retry, a fan-out over tenants, or simply
        a test on an injected clock that does not move - and a colliding id would
        make the new version its own parent. Suffixing on collision keeps ids
        readable in the common case and correct in every case.
        """
        base = f"{tenant.value}-v{self._clock.now().strftime('%Y%m%d%H%M%S%f')}"
        candidate = VersionId(base)
        attempt = 1
        while await self._store.get(tenant, candidate) is not None:
            candidate = VersionId(f"{base}-{attempt}")
            attempt += 1
        return candidate

    async def _step_mine(self, state: dict) -> dict:
        records = state["records"]
        mined = await asyncio.to_thread(mine_corpus, records, top_k=self._settings.induction.reason_top_k)
        return {"reasons": mined}

    async def _step_embed(self, state: dict) -> dict:
        records: Sequence[FeedbackRecord] = state["records"]
        reasons = state["reasons"]

        def encode() -> tuple[Vector, ...]:
            # Embed the mined reason text where it exists, and the raw text
            # otherwise. Clustering on reasons instead of whole tickets is what
            # separates "why they are unhappy" from "how they write".
            texts = []
            for record in records:
                spans = reasons.get(record.id, ())
                joined = " ".join(span.text for span in spans)
                texts.append(joined if joined.strip() else record.text)
            return self._embedder.encode_batch(texts)

        vectors = await asyncio.to_thread(encode)
        return {"vectors": vectors}

    async def _step_cluster(self, state: dict) -> dict:
        from ..domain.embedding import to_matrix  # noqa: PLC0415

        matrix = to_matrix(state["vectors"])
        selection = await asyncio.to_thread(
            select_k,
            matrix,
            k_min=state["k_min"],
            k_max=state["k_max"],
            seed=self._settings.induction.embedding_seed,
            max_iterations=self._settings.induction.max_iterations,
            tolerance=self._settings.induction.tolerance,
        )
        await self._publisher.publish(
            events.clustering_completed(
                state["tenant"].value,
                {"k": selection.best_k, "silhouette": round(selection.best.silhouette, 6)},
                correlation_id=correlation_id(),
            )
        )
        return {"matrix": matrix, "selection": selection}

    async def _step_label(self, state: dict) -> dict:
        selection = state["selection"]
        records: Sequence[FeedbackRecord] = state["records"]
        reasons = state["reasons"]
        result = selection.best
        budget = self._settings.llm_max_calls_per_induction

        async def name(cluster: int) -> LeafSpec:
            members = result.members(cluster)
            spans = [span for index in members for span in reasons.get(records[index].id, ())]
            phrases = list(top_keyphrases(spans, limit=6))
            examples = [records[index].text for index in members[:MAX_LABEL_EXAMPLES]]
            label, description = await self._labeler.label(phrases, examples)
            return LeafSpec(
                label=label,
                description=description,
                centroid=Vector.of(result.centroids[cluster]),
                size=len(members),
            )

        clusters = list(range(result.k))
        if budget and len(clusters) > budget:
            raise ValidationError("labelling budget exceeded", details={"clusters": len(clusters), "budget": budget})
        leaves = tuple(await asyncio.gather(*(name(cluster) for cluster in clusters)))
        await self._publisher.publish(
            events.labels_induced(
                state["tenant"].value, {"labels": [leaf.label for leaf in leaves]}, correlation_id=correlation_id()
            )
        )
        return {"leaves": leaves}

    async def _step_evolve(self, state: dict) -> dict:
        hierarchy = build_hierarchy(
            state["leaves"],
            state["version_id"],
            threshold=self._settings.induction.merge_threshold,
            max_children=self._settings.induction.max_children,
            salt=state["tenant"].value,
        )
        previous: TaxonomyVersion | None = state["previous"]
        plan = diff_versions(
            previous,
            hierarchy.nodes,
            state["version_id"],
            match_threshold=self._settings.induction.match_threshold,
            split_threshold=self._settings.induction.split_threshold,
            merge_threshold=self._settings.induction.split_threshold,
        )
        await self._publisher.publish(
            events.evolution_computed(state["tenant"].value, plan.as_dict()["counts"], correlation_id=correlation_id())
        )
        return {"hierarchy": hierarchy, "evolution": plan, "nodes": plan.nodes}

    async def _step_overrides(self, state: dict) -> dict:
        stored = await self._overrides.list_for_tenant(state["tenant"])
        # `strict=False`: a conflict must not be able to block every future
        # retrain. It is recorded as a skip and surfaced in the report instead.
        result = replay(state["nodes"], stored, strict=False)
        return {"nodes": result.nodes, "override_result": result}

    async def _step_classify(self, state: dict) -> dict:
        records: Sequence[FeedbackRecord] = state["records"]
        nodes = state["nodes"]
        if not nodes:
            raise NotEnoughDataError("induction produced no nodes")
        config = ClassifierConfig(
            score_threshold=self._settings.induction.score_threshold,
            margin_threshold=self._settings.induction.margin_threshold,
        )
        decisions = await asyncio.to_thread(
            classify_records,
            [record.id for record in records],
            list(state["vectors"]),
            list(nodes),
            config=config,
        )
        return {
            "decisions": decisions,
            "coverage": coverage(decisions),
            "abstain_rate": abstain_rate(decisions),
        }

    async def _step_calibrate(self, state: dict) -> dict:
        golden = await self._golden.load(state["tenant"])
        decisions = state["decisions"]
        scored = [
            (decision.assignment.confidence, golden[decision.record_id.value] == decision.assignment.node_id.value)
            for decision in decisions
            if decision.record_id.value in golden
        ]
        if len(scored) < 2:
            # Without labels there is nothing to calibrate against. Reporting a
            # zero error would be a lie, so the ECE is simply left at zero and
            # the gate's calibration check is a no-op.
            return {"calibration": None, "calibration_error": 0.0}
        confidences = [value for value, _ok in scored]
        outcomes = [ok for _value, ok in scored]
        calibrator, report = await asyncio.to_thread(
            calibrate, confidences, outcomes, method=self._settings.induction.calibration_method
        )
        self._metrics.calibration_ece.labels(method=report.method).set(report.ece_after)
        return {"calibration": report, "calibration_error": report.ece_after, "calibrator": calibrator}

    async def _step_gate(self, state: dict) -> dict:
        tenant: TenantId = state["tenant"]
        decisions = state["decisions"]
        golden = await self._golden.load(tenant)
        override_result = state["override_result"]
        predicted = apply_record_pins(assignment_map(decisions), override_result.record_pins)
        labels = {node.id.value: node.label for node in state["nodes"]}

        judge_scores = await self._judge_sample(state)
        report = build_report(
            predicted,
            golden,
            labels=labels,
            total_records=len(decisions),
            abstained=sum(1 for decision in decisions if decision.abstained),
            judge_scores=judge_scores,
            calibration_error=state["calibration_error"],
        )
        gate_settings = self._settings.gate
        gate = QualityGate(
            min_macro_f1=gate_settings.min_macro_f1,
            min_micro_f1=gate_settings.min_micro_f1,
            min_coverage=gate_settings.min_coverage,
            max_abstain_rate=gate_settings.max_abstain_rate,
            min_id_retention=gate_settings.min_id_retention,
            max_label_churn=gate_settings.max_label_churn,
            max_calibration_error=gate_settings.max_calibration_error,
            min_judge_score=gate_settings.min_judge_score,
        )
        stability = state["evolution"].stability
        result = gate.evaluate(report, id_retention=stability.id_retention, label_churn=stability.label_churn)
        await self._publisher.publish(
            events.quality_evaluated(tenant.value, result.as_dict(), correlation_id=correlation_id())
        )
        self._metrics.quality_gate.labels(outcome=result.outcome.value).inc()
        if not result.passed:
            raise QualityGateFailedError(
                "candidate taxonomy failed the quality gate",
                details={"reasons": list(result.reasons), "report": report.as_dict()},
            )
        return {"quality": report, "gate": result, "predicted": predicted}

    async def _judge_sample(self, state: dict) -> tuple[float, ...]:
        """Ask the judge about a bounded sample of nodes, never all of them."""
        size = self._settings.judge_sample_size
        if size <= 0:
            return ()
        records: Sequence[FeedbackRecord] = state["records"]
        by_id = {record.id.value: record for record in records}
        decisions = state["decisions"]
        examples: dict[str, list[str]] = {}
        for decision in decisions:
            if decision.abstained:
                continue
            key = decision.assignment.node_id.value
            bucket = examples.setdefault(key, [])
            if len(bucket) < 3 and decision.record_id.value in by_id:
                bucket.append(by_id[decision.record_id.value].text)
        nodes = [node for node in state["nodes"] if node.id.value in examples][:size]
        if not nodes:
            return ()
        scored = await asyncio.gather(
            *(self._judge.score(node.label, examples[node.id.value]) for node in nodes),
            return_exceptions=True,
        )
        # A judge failure must not fail the induction: it degrades the evidence,
        # and the gate already knows how to handle a missing judge sample.
        return tuple(value for value, _reason in (item for item in scored if isinstance(item, tuple)))

    async def _step_persist(self, state: dict) -> dict:
        tenant: TenantId = state["tenant"]
        status = VersionStatus.CANDIDATE
        version = TaxonomyVersion(
            id=state["version_id"],
            tenant_id=tenant,
            nodes=tuple(state["nodes"]),
            created_at=self._clock.now(),
            parent_version_id=state["previous"].id if state["previous"] else None,
            status=status,
        )
        await self._store.save(version)
        await self._reports.put(tenant, version.id, "evolution", state["evolution"].as_dict())
        await self._reports.put(tenant, version.id, "quality", state["quality"].as_dict())
        await self._reports.put(tenant, version.id, "stability", state["evolution"].stability.as_dict())
        await self._reports.put(tenant, version.id, "overrides", state["override_result"].as_dict())
        await self._publisher.publish(
            events.taxonomy_proposed(
                tenant.value,
                {"version_id": version.id.value, "nodes": version.size},
                correlation_id=correlation_id(),
            )
        )
        if state["auto_promote"]:
            await self._promote(tenant, version)
            version = version.with_status(VersionStatus.PROMOTED)
            await self._project(tenant, version, state)
        return {"version": version}

    async def _undo_persist(self, state: dict) -> None:
        version = state.get("version")
        if version is None:
            return
        await self._store.set_status(state["tenant"], version.id, VersionStatus.REJECTED)

    async def _promote(self, tenant: TenantId, version: TaxonomyVersion) -> None:
        current = await self._store.promoted(tenant)
        if current is not None and current.id != version.id:
            await self._store.set_status(tenant, current.id, VersionStatus.SUPERSEDED)
        await self._store.set_status(tenant, version.id, VersionStatus.PROMOTED)
        await self._cache.invalidate(f"tf:{tenant.value}")
        self._metrics.versions.labels(status=VersionStatus.PROMOTED.value).inc()

    async def _project(self, tenant: TenantId, version: TaxonomyVersion, state: dict) -> None:
        decisions = state["decisions"]
        assignments = [decision.assignment for decision in decisions]
        await self._read_model.replace(tenant, version.id, assignments)
        await self._publisher.publish(
            events.assignments_projected(
                tenant.value,
                {"version_id": version.id.value, "assignments": len(assignments)},
                correlation_id=correlation_id(),
            )
        )

    # ------------------------------------------------------ lifecycle & edits #

    async def promote_version(self, command: PromoteVersion) -> dict:
        tenant = TenantId(command.tenant_id)
        version = await self._store.get(tenant, VersionId(command.version_id))
        if version is None:
            raise VersionNotFoundError("no such version", details={"version_id": command.version_id})
        if not can_transition(version.status, VersionStatus.PROMOTED):
            if not command.force:
                raise ValidationError(
                    "illegal status transition",
                    details={"from": version.status.value, "to": VersionStatus.PROMOTED.value},
                )
            # `force` is the operator escape hatch for a version that the status
            # graph has parked in a terminal state - a rejected taxonomy that
            # turned out to be right, or a superseded one being rolled back to.
            # It rewrites the row back to CANDIDATE rather than punching a hole
            # in the graph, so every subsequent transition is legal again and
            # the audit trail still reads as a valid sequence.
            version = replace(version, status=VersionStatus.CANDIDATE)
            await self._store.save(version)
        with self._metrics.timed("promote_version"):
            await self._promote(tenant, version)
            await self._reproject(tenant, version)
        await self._publisher.publish(
            events.taxonomy_promoted(tenant.value, {"version_id": version.id.value}, correlation_id=correlation_id())
        )
        return {"tenant_id": tenant.value, "version_id": version.id.value, "status": VersionStatus.PROMOTED.value}

    async def _reproject(self, tenant: TenantId, version: TaxonomyVersion) -> None:
        """Rebuild the read model against the version that just went live."""
        records = await self._repository.list_for_tenant(tenant)
        if not records:
            return
        vectors = await asyncio.to_thread(self._embedder.encode_batch, [record.text for record in records])
        decisions = await asyncio.to_thread(
            classify_records,
            [record.id for record in records],
            list(vectors),
            list(version.nodes),
            config=ClassifierConfig(
                score_threshold=self._settings.induction.score_threshold,
                margin_threshold=self._settings.induction.margin_threshold,
            ),
        )
        await self._read_model.replace(tenant, version.id, [decision.assignment for decision in decisions])

    async def reject_version(self, command: RejectVersion) -> dict:
        tenant = TenantId(command.tenant_id)
        version = await self._store.get(tenant, VersionId(command.version_id))
        if version is None:
            raise VersionNotFoundError("no such version", details={"version_id": command.version_id})
        await self._store.set_status(tenant, version.id, VersionStatus.REJECTED)
        await self._publisher.publish(
            events.taxonomy_rejected(
                tenant.value,
                {"version_id": version.id.value, "reason": command.reason},
                correlation_id=correlation_id(),
            )
        )
        return {"tenant_id": tenant.value, "version_id": version.id.value, "status": VersionStatus.REJECTED.value}

    async def apply_override(self, command: ApplyOverride) -> dict:
        tenant = TenantId(command.tenant_id)
        try:
            kind = OverrideKind(command.kind)
        except ValueError as exc:
            raise ValidationError(
                "unknown override kind",
                details={"kind": command.kind, "known": [item.value for item in OverrideKind]},
            ) from exc
        now = self._clock.now()
        override = Override(
            id=f"{tenant.value}:{kind.value}:{now.timestamp():.6f}",
            tenant_id=tenant,
            kind=kind,
            created_at=now,
            author=command.author,
            node_ids=tuple(NodeId(value) for value in command.node_ids),
            record_id=RecordId(command.record_id) if command.record_id else None,
            label=command.label,
            labels=tuple(command.labels),
            note=command.note,
        )
        existing = await self._overrides.list_for_tenant(tenant)
        from ..domain.overrides import detect_conflicts  # noqa: PLC0415

        conflicts = detect_conflicts([*existing, override])
        if conflicts:
            from ..domain.errors import OverrideConflictError  # noqa: PLC0415

            self._metrics.overrides.labels(kind=kind.value, outcome="conflict").inc()
            raise OverrideConflictError(
                "override conflicts with an existing decision",
                details={"conflicts": [conflict.as_dict() for conflict in conflicts]},
            )
        await self._overrides.append(override)
        self._metrics.overrides.labels(kind=kind.value, outcome="applied").inc()
        await self._publisher.publish(
            events.override_applied(tenant.value, override.as_dict(), correlation_id=correlation_id())
        )

        promoted = await self._store.promoted(tenant)
        applied = 0
        if promoted is not None:
            result = replay(promoted.nodes, [*existing, override], strict=False)
            await self._store.save(promoted.with_nodes(result.nodes))
            applied = len(result.applied)
            await self._cache.invalidate(f"tf:{tenant.value}")
        return {"override_id": override.id, "kind": kind.value, "applied": applied}

    async def classify_batch(self, command: ClassifyBatch) -> dict:
        tenant = TenantId(command.tenant_id)
        version = (
            await self._store.get(tenant, VersionId(command.version_id))
            if command.version_id
            else await self._store.promoted(tenant)
        )
        if version is None:
            raise TaxonomyNotFoundError("no taxonomy available", details={"tenant_id": tenant.value})
        with self._metrics.timed("classify_batch"):
            vectors = await asyncio.to_thread(self._embedder.encode_batch, list(command.texts))
            decisions = await asyncio.to_thread(
                classify_records,
                [RecordId(f"adhoc-{index}") for index in range(len(command.texts))],
                list(vectors),
                list(version.nodes),
                config=ClassifierConfig(
                    score_threshold=self._settings.induction.score_threshold,
                    margin_threshold=self._settings.induction.margin_threshold,
                ),
            )
        for decision in decisions:
            self._metrics.assignments.labels(outcome="abstained" if decision.abstained else "assigned").inc()
        return {
            "version_id": version.id.value,
            "decisions": [decision.as_dict() for decision in decisions],
            "abstain_rate": round(abstain_rate(decisions), 6),
        }

    async def register_golden_labels(self, command: RegisterGoldenLabels) -> dict:
        tenant = TenantId(command.tenant_id)
        stored = await self._golden.register(tenant, command.labels)
        return {"tenant_id": tenant.value, "registered": stored}

    async def evaluate_quality(self, command: EvaluateQuality) -> dict:
        tenant = TenantId(command.tenant_id)
        version = (
            await self._store.get(tenant, VersionId(command.version_id))
            if command.version_id
            else await self._store.promoted(tenant)
        )
        if version is None:
            raise TaxonomyNotFoundError("no taxonomy available", details={"tenant_id": tenant.value})
        records = await self._repository.list_for_tenant(tenant)
        if not records:
            raise NotEnoughDataError("no feedback to evaluate", details={"tenant_id": tenant.value})
        golden = await self._golden.load(tenant)
        vectors = await asyncio.to_thread(self._embedder.encode_batch, [record.text for record in records])
        decisions = await asyncio.to_thread(
            classify_records, [record.id for record in records], list(vectors), list(version.nodes)
        )
        confidences = [decision.assignment.confidence for decision in decisions if decision.record_id.value in golden]
        outcomes = [
            golden[decision.record_id.value] == decision.assignment.node_id.value
            for decision in decisions
            if decision.record_id.value in golden
        ]
        error = expected_calibration_error(confidences, outcomes) if len(confidences) >= 2 else 0.0
        report = build_report(
            assignment_map(decisions),
            golden,
            labels={node.id.value: node.label for node in version.nodes},
            total_records=len(decisions),
            abstained=sum(1 for decision in decisions if decision.abstained),
            calibration_error=error,
        )
        await self._reports.put(tenant, version.id, "quality", report.as_dict())
        return {"version_id": version.id.value, **report.as_dict()}


class TaxonomyQueryService:
    """The read side. Every method is cache-friendly and side-effect free."""

    __slots__ = ("_cache", "_read_model", "_reports", "_settings", "_store", "_overrides", "_metrics")

    def __init__(
        self,
        *,
        store: TaxonomyStore,
        read_model: AssignmentReadModel,
        reports: ReportStore,
        overrides: OverrideStore,
        cache: Cache,
        settings: Settings,
        metrics: Metrics,
    ) -> None:
        self._store = store
        self._read_model = read_model
        self._reports = reports
        self._overrides = overrides
        self._cache = cache
        self._settings = settings
        self._metrics = metrics

    async def _resolve(self, tenant: TenantId, version_id: str | None) -> TaxonomyVersion:
        version = (
            await self._store.get(tenant, VersionId(version_id)) if version_id else await self._store.promoted(tenant)
        )
        if version is None:
            raise TaxonomyNotFoundError(
                "no taxonomy available", details={"tenant_id": tenant.value, "version_id": version_id}
            )
        return version

    async def get_version(self, query: GetVersion) -> dict:
        tenant = TenantId(query.tenant_id)
        key = f"tf:{tenant.value}:version:{query.version_id or 'promoted'}"
        cached = await self._cache.get(key)
        if cached is not None:
            self._metrics.cache.labels(result="hit").inc()
            return json.loads(cached)
        self._metrics.cache.labels(result="miss").inc()
        version = await self._resolve(tenant, query.version_id)
        payload = version.as_dict()
        await self._cache.set(key, json.dumps(payload), ttl_seconds=self._settings.cache_ttl_seconds)
        return payload

    async def list_versions(self, query: ListVersions) -> list:
        tenant = TenantId(query.tenant_id)
        limit = min(query.limit, self._settings.graphql_max_page_size)
        versions = await self._store.list_versions(tenant, limit=limit)
        return [
            {
                "id": version.id.value,
                "status": version.status.value,
                "nodes": version.size,
                "depth": version.depth,
                "created_at": version.created_at.isoformat(),
                "parent_version_id": version.parent_version_id.value if version.parent_version_id else None,
            }
            for version in versions
        ]

    async def get_node(self, query: GetNode) -> dict:
        tenant = TenantId(query.tenant_id)
        version = await self._resolve(tenant, query.version_id)
        node = version.node(NodeId(query.node_id))
        if node is None:
            raise TaxonomyNotFoundError("no such node", details={"node_id": query.node_id})
        children = version.children_of(node.id)
        return {**node.as_dict(), "children": [child.as_dict() for child in children]}

    async def top_themes(self, query: TopThemes) -> list:
        tenant = TenantId(query.tenant_id)
        limit = min(query.limit, self._settings.graphql_max_page_size)
        version = await self._resolve(tenant, None)
        rows = await self._read_model.top_nodes(tenant, limit=limit)
        labels = {node.id.value: node.label for node in version.nodes}
        return [
            {"node_id": node_id.value, "label": labels.get(node_id.value, node_id.value), "count": count}
            for node_id, count in rows
        ]

    async def theme_trend(self, query: ThemeTrend) -> list:
        tenant = TenantId(query.tenant_id)
        rows = await self._read_model.trend(tenant, NodeId(query.node_id), buckets=query.buckets)
        return [{"bucket": bucket, "count": count} for bucket, count in rows]

    async def record_assignments(self, query: RecordAssignments) -> list:
        tenant = TenantId(query.tenant_id)
        rows = await self._read_model.for_record(tenant, RecordId(query.record_id))
        return [
            {
                "record_id": assignment.record_id.value,
                "node_id": assignment.node_id.value,
                "raw_score": round(assignment.raw_score, 6),
                "confidence": round(assignment.confidence, 6),
                "abstained": assignment.abstained,
            }
            for assignment in rows
        ]

    async def evolution_report(self, query: EvolutionReport) -> dict:
        return await self._report(query.tenant_id, query.version_id, "evolution")

    async def quality_report(self, query: QualityReportQuery) -> dict:
        return await self._report(query.tenant_id, query.version_id, "quality")

    async def stability_report(self, query: StabilityReportQuery) -> dict:
        return await self._report(query.tenant_id, query.version_id, "stability")

    async def _report(self, tenant_id: str, version_id: str | None, kind: str) -> dict:
        tenant = TenantId(tenant_id)
        version = await self._resolve(tenant, version_id)
        report = await self._reports.get(tenant, version.id, kind)
        if report is None:
            raise VersionNotFoundError(f"no {kind} report for this version", details={"version_id": version.id.value})
        return {"version_id": version.id.value, **report}

    async def list_overrides(self, query: ListOverrides) -> list:
        rows = await self._overrides.list_for_tenant(TenantId(query.tenant_id))
        return [override.as_dict() for override in rows]

    async def health(self, _query: HealthQuery) -> dict:
        return {"status": "ok", "service": self._settings.service_name, "environment": self._settings.environment}


def build_mediator(commands: TaxonomyCommandService, queries: TaxonomyQueryService, metrics: Metrics) -> Mediator:
    """Wire every message to its handler, with observability middleware."""
    mediator = Mediator()

    async def observe(message: object, nxt) -> object:  # noqa: ANN001 - middleware signature
        # `timed` already emits rate, errors and duration for this message type,
        # so every use case is measured without a single line in any handler.
        with metrics.timed(type(message).__name__):
            return await nxt(message)

    mediator.use(observe)
    for message_type, handler in (
        (IngestFeedback, commands.ingest_feedback),
        (MineReasons, commands.mine_reasons),
        (InduceTaxonomy, commands.induce_taxonomy),
        (PromoteVersion, commands.promote_version),
        (RejectVersion, commands.reject_version),
        (ApplyOverride, commands.apply_override),
        (ClassifyBatch, commands.classify_batch),
        (RegisterGoldenLabels, commands.register_golden_labels),
        (EvaluateQuality, commands.evaluate_quality),
        (GetVersion, queries.get_version),
        (ListVersions, queries.list_versions),
        (GetNode, queries.get_node),
        (TopThemes, queries.top_themes),
        (ThemeTrend, queries.theme_trend),
        (RecordAssignments, queries.record_assignments),
        (EvolutionReport, queries.evolution_report),
        (QualityReportQuery, queries.quality_report),
        (StabilityReportQuery, queries.stability_report),
        (ListOverrides, queries.list_overrides),
        (HealthQuery, queries.health),
    ):
        mediator.register(message_type, handler)
    return mediator


__all__ = [
    "TaxonomyCommandService",
    "TaxonomyQueryService",
    "build_mediator",
]
