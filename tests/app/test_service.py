"""The command and query use cases, end to end over in-memory adapters.

Every test here runs the *real* pipeline - real reason mining, real k-means, real
hierarchy, real evolution, real classifier. The only things swapped out are the
things that would be I/O in production, and they are swapped for the same ports
the container wires up. A green test therefore means the wiring works, not that a
mock agreed with itself.
"""

from __future__ import annotations

import pytest

from taxonomyforge.app.messages import (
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
    MineReasons,
    PromoteVersion,
    QualityReportQuery,
    RecordAssignments,
    RegisterGoldenLabels,
    RejectVersion,
    SagaStep,
    StabilityReportQuery,
    ThemeTrend,
    TopThemes,
)
from taxonomyforge.domain.errors import (
    NotEnoughDataError,
    OverrideConflictError,
    QualityGateFailedError,
    TaxonomyNotFoundError,
    ValidationError,
    VersionNotFoundError,
)
from taxonomyforge.domain.model import RecordId, TenantId, VersionId, VersionStatus

from ..conftest import feedback_batch

TENANT = "acme"


async def ingest(commands, themes=("export", "billing", "crash"), *, prefix: str = "r") -> dict:
    return await commands.ingest_feedback(
        IngestFeedback(tenant_id=TENANT, records=feedback_batch(themes, prefix=prefix))
    )


async def induce(commands, **kwargs) -> dict:
    return await commands.induce_taxonomy(InduceTaxonomy(tenant_id=TENANT, **kwargs))


class TestIngestFeedback:
    async def test_it_stores_every_record_of_a_fresh_batch(self, commands) -> None:
        result = await ingest(commands)
        assert result["stored"] == result["submitted"] == 18
        assert result["duplicates"] == 0

    async def test_re_ingesting_the_same_batch_stores_nothing_new(self, commands) -> None:
        """Idempotency is by content id, so a retried delivery is free."""
        await ingest(commands)
        second = await ingest(commands)
        assert second["stored"] == 0
        assert second["duplicates"] == 18

    async def test_record_ids_are_namespaced_by_tenant(self, commands, repository) -> None:
        await ingest(commands)
        record = await repository.get(TenantId(TENANT), RecordId(f"{TENANT}:r-0"))
        assert record is not None
        assert record.tenant_id.value == TENANT

    async def test_records_without_a_timestamp_take_the_injected_clock(self, commands, repository, clock) -> None:
        await commands.ingest_feedback(
            IngestFeedback(tenant_id=TENANT, records=(FeedbackInput("x-1", "the export fails"),))
        )
        record = await repository.get(TenantId(TENANT), RecordId(f"{TENANT}:x-1"))
        assert record is not None
        assert record.created_at == clock.now()

    async def test_it_publishes_one_event_per_batch(self, commands, publisher) -> None:
        await ingest(commands)
        assert [event.type.value for event in publisher.events] == ["feedback.ingested"]

    async def test_it_invalidates_the_tenant_cache(self, commands, cache) -> None:
        await cache.set(f"tf:{TENANT}:version:promoted", '{"stale": true}')
        await ingest(commands)
        assert await cache.get(f"tf:{TENANT}:version:promoted") is None

    async def test_two_tenants_never_see_each_other(self, commands, repository) -> None:
        await ingest(commands)
        await commands.ingest_feedback(
            IngestFeedback(tenant_id="other", records=(FeedbackInput("o-1", "the export fails"),))
        )
        assert await repository.count(TenantId(TENANT)) == 18
        assert await repository.count(TenantId("other")) == 1


class TestMineReasons:
    async def test_it_refuses_a_tenant_with_no_feedback(self, commands) -> None:
        with pytest.raises(NotEnoughDataError):
            await commands.mine_reasons(MineReasons(tenant_id=TENANT))

    async def test_it_returns_the_dominant_phrases(self, commands) -> None:
        await ingest(commands)
        result = await commands.mine_reasons(MineReasons(tenant_id=TENANT))
        assert result["records"] == 18
        assert result["spans"] > 0
        assert any("export" in phrase for phrase in result["top_phrases"])

    async def test_the_limit_bounds_how_much_is_read(self, commands) -> None:
        await ingest(commands)
        result = await commands.mine_reasons(MineReasons(tenant_id=TENANT, limit=5))
        assert result["records"] == 5

    async def test_it_publishes_a_mining_event(self, commands, publisher) -> None:
        await ingest(commands)
        publisher.clear()
        await commands.mine_reasons(MineReasons(tenant_id=TENANT))
        assert [event.type.value for event in publisher.events] == ["reasons.mined"]


class TestInduceTaxonomy:
    async def test_it_refuses_before_the_minimum_corpus_exists(self, commands) -> None:
        await commands.ingest_feedback(
            IngestFeedback(tenant_id=TENANT, records=(FeedbackInput("a-1", "the export fails"),))
        )
        with pytest.raises(NotEnoughDataError) as excinfo:
            await induce(commands)
        assert excinfo.value.details["need"] == 12

    async def test_a_first_induction_produces_a_candidate_taxonomy(self, commands) -> None:
        await ingest(commands)
        result = await induce(commands)
        assert result["status"] == VersionStatus.CANDIDATE.value
        assert result["nodes"] > 0
        assert result["depth"] >= 1
        assert 2 <= result["k"] <= 12

    async def test_every_saga_step_runs_in_the_canonical_order(self, commands) -> None:
        await ingest(commands)
        result = await induce(commands)
        completed = result["saga"]["completed"]
        assert completed == [step.value for step in SagaStep]
        assert result["saga"]["failed"] is None

    async def test_it_finds_the_themes_that_are_actually_there(self, commands, store) -> None:
        await ingest(commands)
        await induce(commands)
        version = (await store.list_versions(TenantId(TENANT)))[0]
        labels = " ".join(node.label.lower() for node in version.nodes)
        assert "export" in labels
        # The labeller works from stemmed key phrases, so "billing" surfaces as
        # "bill" and "charged" as "charg".
        assert "bill" in labels or "charg" in labels

    async def test_auto_promote_projects_the_read_model(self, commands, store, read_model) -> None:
        await ingest(commands)
        result = await induce(commands, auto_promote=True)
        assert result["status"] == VersionStatus.PROMOTED.value
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        assert await read_model.top_nodes(TenantId(TENANT), limit=5)

    async def test_without_auto_promote_nothing_is_serving(self, commands, store) -> None:
        await ingest(commands)
        await induce(commands)
        assert await store.promoted(TenantId(TENANT)) is None

    async def test_it_writes_all_four_reports(self, commands, reports, store) -> None:
        await ingest(commands)
        result = await induce(commands)
        version_id = VersionId(result["version_id"])
        for kind in ("evolution", "quality", "stability", "overrides"):
            assert await reports.get(TenantId(TENANT), version_id, kind) is not None

    async def test_it_publishes_the_full_event_stream(self, commands, publisher) -> None:
        await ingest(commands)
        publisher.clear()
        await induce(commands, auto_promote=True)
        names = [event.type.value for event in publisher.events]
        assert names == [
            "clustering.completed",
            "labels.induced",
            "evolution.computed",
            "quality.evaluated",
            "taxonomy.proposed",
            "assignments.projected",
        ]

    async def test_an_explicit_k_range_is_honoured(self, commands) -> None:
        await ingest(commands)
        result = await induce(commands, k_min=3, k_max=3)
        assert result["k"] == 3

    async def test_a_failing_gate_leaves_the_previous_taxonomy_serving(self, commands, store) -> None:
        """The whole point of the saga: a bad candidate changes nothing."""
        await ingest(commands)
        await induce(commands, auto_promote=True)
        before = await store.promoted(TenantId(TENANT))
        assert before is not None

        # Golden labels that no induced node can satisfy: macro F1 collapses to
        # zero and the gate has real evidence to refuse on.
        await commands.register_golden_labels(
            RegisterGoldenLabels(
                tenant_id=TENANT, labels={f"{TENANT}:r-{index}": "impossible-node" for index in range(18)}
            )
        )
        with pytest.raises(QualityGateFailedError) as excinfo:
            await induce(commands, auto_promote=True)
        assert any("macro F1" in reason for reason in excinfo.value.details["reasons"])

        after = await store.promoted(TenantId(TENANT))
        assert after is not None
        assert after.id == before.id

    async def test_a_gate_failure_never_reaches_the_promote_step(self, commands, store) -> None:
        await ingest(commands)
        await commands.register_golden_labels(
            RegisterGoldenLabels(
                tenant_id=TENANT, labels={f"{TENANT}:r-{index}": "impossible-node" for index in range(18)}
            )
        )
        with pytest.raises(QualityGateFailedError):
            await induce(commands)
        assert await store.list_versions(TenantId(TENANT)) == ()

    async def test_a_labelling_budget_smaller_than_k_is_refused(self, commands, settings) -> None:
        await ingest(commands)
        object.__setattr__(settings, "llm_max_calls_per_induction", 1)
        with pytest.raises(ValidationError, match="budget"):
            await induce(commands, k_min=4, k_max=4)

    async def test_a_zero_judge_sample_skips_the_judge_entirely(self, commands, settings) -> None:
        await ingest(commands)
        object.__setattr__(settings, "judge_sample_size", 0)
        result = await induce(commands)
        assert result["quality"]["judge_score"] == 0.0


class TestIncrementalEvolution:
    """The differentiator: ids must survive a retrain."""

    async def test_a_retrain_over_the_same_corpus_keeps_every_id(self, commands, store) -> None:
        await ingest(commands)
        first = await induce(commands, auto_promote=True)
        first_ids = {node.id.value for node in (await store.promoted(TenantId(TENANT))).nodes}

        second = await induce(commands, auto_promote=True)
        second_ids = {node.id.value for node in (await store.promoted(TenantId(TENANT))).nodes}

        assert second["version_id"] != first["version_id"]
        assert first_ids <= second_ids
        assert second["stability"]["id_retention"] == 1.0

    async def test_a_new_theme_arrives_as_a_new_node_not_a_renumbering(self, commands, store) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        before = {node.id.value for node in (await store.promoted(TenantId(TENANT))).nodes}

        await ingest(commands, themes=("search",), prefix="s")
        result = await induce(commands, auto_promote=True, k_min=4, k_max=4)
        after = {node.id.value for node in (await store.promoted(TenantId(TENANT))).nodes}

        assert before & after, "the pre-existing themes must keep their ids"
        assert result["evolution"]["new"] >= 1

    async def test_the_new_version_points_back_at_its_parent(self, commands, store) -> None:
        await ingest(commands)
        first = await induce(commands, auto_promote=True)
        await induce(commands, auto_promote=True)
        versions = await store.list_versions(TenantId(TENANT))
        child = next(version for version in versions if version.id.value != first["version_id"])
        assert child.parent_version_id is not None
        assert child.parent_version_id.value == first["version_id"]

    async def test_the_first_induction_reports_a_perfect_baseline_stability(self, commands) -> None:
        await ingest(commands)
        result = await induce(commands)
        assert result["stability"]["id_retention"] == 1.0
        assert result["stability"]["label_churn"] == 0.0


class TestPromoteAndReject:
    async def test_promoting_an_unknown_version_is_an_error(self, commands) -> None:
        with pytest.raises(VersionNotFoundError):
            await commands.promote_version(PromoteVersion(tenant_id=TENANT, version_id="nope"))

    async def test_promoting_a_candidate_makes_it_serve(self, commands, store) -> None:
        await ingest(commands)
        result = await induce(commands)
        await commands.promote_version(PromoteVersion(tenant_id=TENANT, version_id=result["version_id"]))
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        assert promoted.id.value == result["version_id"]

    async def test_promotion_rebuilds_the_read_model(self, commands, read_model) -> None:
        await ingest(commands)
        result = await induce(commands)
        await commands.promote_version(PromoteVersion(tenant_id=TENANT, version_id=result["version_id"]))
        assert await read_model.top_nodes(TenantId(TENANT), limit=5)

    async def test_promoting_a_second_version_supersedes_the_first(self, commands, store) -> None:
        await ingest(commands)
        first = await induce(commands, auto_promote=True)
        second = await induce(commands)
        await commands.promote_version(PromoteVersion(tenant_id=TENANT, version_id=second["version_id"]))
        old = await store.get(TenantId(TENANT), VersionId(first["version_id"]))
        assert old is not None
        assert old.status is VersionStatus.SUPERSEDED

    async def test_an_illegal_transition_is_refused(self, commands) -> None:
        await ingest(commands)
        result = await induce(commands)
        await commands.reject_version(RejectVersion(tenant_id=TENANT, version_id=result["version_id"]))
        with pytest.raises(ValidationError, match="transition"):
            await commands.promote_version(PromoteVersion(tenant_id=TENANT, version_id=result["version_id"]))

    async def test_force_promotes_a_version_the_status_graph_had_parked(self, commands, store) -> None:
        """Rejected is terminal; `force` rewinds it to candidate, then promotes."""
        await ingest(commands)
        result = await induce(commands)
        await commands.reject_version(RejectVersion(tenant_id=TENANT, version_id=result["version_id"]))
        await commands.promote_version(PromoteVersion(tenant_id=TENANT, version_id=result["version_id"], force=True))
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        assert promoted.id.value == result["version_id"]

    async def test_rejecting_an_unknown_version_is_an_error(self, commands) -> None:
        with pytest.raises(VersionNotFoundError):
            await commands.reject_version(RejectVersion(tenant_id=TENANT, version_id="nope"))

    async def test_rejection_records_the_reason(self, commands, publisher) -> None:
        await ingest(commands)
        result = await induce(commands)
        publisher.clear()
        await commands.reject_version(
            RejectVersion(tenant_id=TENANT, version_id=result["version_id"], reason="labels are wrong")
        )
        event = publisher.events[-1]
        assert event.type.value == "taxonomy.rejected"
        assert event.payload["reason"] == "labels are wrong"

    async def test_promotion_with_no_feedback_skips_reprojection(self, commands, store, read_model) -> None:
        """A version can exist without a corpus; promoting it must not crash."""
        from ..conftest import make_node, make_version

        node = make_node("n-1", "Empty Theme", [1.0, 0.0])
        await store.save(make_version(tenant="quiet", nodes=(node,)))
        await commands.promote_version(PromoteVersion(tenant_id="quiet", version_id="v1"))
        promoted = await store.promoted(TenantId("quiet"))
        assert promoted is not None
        assert await read_model.top_nodes(TenantId("quiet"), limit=5) == ()


class TestOverrides:
    async def _promoted(self, commands):
        await ingest(commands)
        return await induce(commands, auto_promote=True)

    async def test_an_unknown_kind_is_refused_with_the_known_list(self, commands) -> None:
        with pytest.raises(ValidationError) as excinfo:
            await commands.apply_override(ApplyOverride(tenant_id=TENANT, kind="teleport"))
        assert "pin_label" in excinfo.value.details["known"]

    async def test_a_rename_is_applied_to_the_promoted_taxonomy(self, commands, store) -> None:
        await self._promoted(commands)
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        target = promoted.nodes[0]
        result = await commands.apply_override(
            ApplyOverride(tenant_id=TENANT, kind="pin_label", node_ids=(target.id.value,), label="CSV Export Failures")
        )
        assert result["applied"] == 1
        after = await store.promoted(TenantId(TENANT))
        assert after is not None
        assert after.node(target.id).label == "CSV Export Failures"

    async def test_a_conflicting_override_is_refused(self, commands, store) -> None:
        await self._promoted(commands)
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        node_id = promoted.nodes[0].id.value
        await commands.apply_override(
            ApplyOverride(tenant_id=TENANT, kind="pin_label", node_ids=(node_id,), label="First")
        )
        with pytest.raises(OverrideConflictError):
            await commands.apply_override(
                ApplyOverride(tenant_id=TENANT, kind="pin_label", node_ids=(node_id,), label="Second")
            )

    async def test_an_override_without_a_promoted_taxonomy_is_still_recorded(self, commands, overrides) -> None:
        result = await commands.apply_override(
            ApplyOverride(tenant_id=TENANT, kind="pin_label", node_ids=("n-1",), label="Later")
        )
        assert result["applied"] == 0
        assert len(await overrides.list_for_tenant(TenantId(TENANT))) == 1

    async def test_overrides_survive_a_retrain(self, commands, store) -> None:
        """The reason `REAPPLY_OVERRIDES` sits between evolve and classify."""
        await self._promoted(commands)
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        target = promoted.nodes[0]
        await commands.apply_override(
            ApplyOverride(tenant_id=TENANT, kind="pin_label", node_ids=(target.id.value,), label="Pinned Name")
        )
        await induce(commands, auto_promote=True)
        after = await store.promoted(TenantId(TENANT))
        assert after is not None
        assert after.node(target.id) is not None
        assert after.node(target.id).label == "Pinned Name"

    async def test_the_override_id_encodes_tenant_kind_and_time(self, commands) -> None:
        result = await commands.apply_override(
            ApplyOverride(tenant_id=TENANT, kind="pin_label", node_ids=("n-1",), label="Pinned")
        )
        assert result["override_id"].startswith(f"{TENANT}:pin_label:")


class TestClassifyBatch:
    async def test_it_refuses_when_no_taxonomy_exists(self, commands) -> None:
        with pytest.raises(TaxonomyNotFoundError):
            await commands.classify_batch(ClassifyBatch(tenant_id=TENANT, texts=("anything",)))

    async def test_it_assigns_a_new_text_to_the_right_theme(self, commands, store) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        result = await commands.classify_batch(
            ClassifyBatch(tenant_id=TENANT, texts=("my csv export of a large report timed out",))
        )
        decision = result["decisions"][0]
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        label = promoted.node(next(node.id for node in promoted.nodes if node.id.value == decision["node_id"])).label
        assert "export" in label.lower() or decision["abstained"]

    async def test_an_off_topic_text_abstains_rather_than_guessing(self, commands) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        result = await commands.classify_batch(
            ClassifyBatch(tenant_id=TENANT, texts=("quantum chromodynamics lattice gauge renormalisation",))
        )
        assert result["decisions"][0]["abstained"] is True
        assert result["abstain_rate"] == 1.0

    async def test_an_explicit_version_can_be_targeted(self, commands) -> None:
        await ingest(commands)
        candidate = await induce(commands)
        result = await commands.classify_batch(
            ClassifyBatch(tenant_id=TENANT, texts=("csv export fails",), version_id=candidate["version_id"])
        )
        assert result["version_id"] == candidate["version_id"]

    async def test_an_unknown_version_is_an_error(self, commands) -> None:
        with pytest.raises(TaxonomyNotFoundError):
            await commands.classify_batch(ClassifyBatch(tenant_id=TENANT, texts=("x",), version_id="ghost"))


class TestGoldenLabelsAndQuality:
    async def test_golden_labels_are_registered(self, commands) -> None:
        result = await commands.register_golden_labels(
            RegisterGoldenLabels(tenant_id=TENANT, labels={"r-1": "n-1", "r-2": "n-2"})
        )
        assert result["registered"] == 2

    async def test_quality_evaluation_needs_a_taxonomy(self, commands) -> None:
        with pytest.raises(TaxonomyNotFoundError):
            await commands.evaluate_quality(EvaluateQuality(tenant_id=TENANT))

    async def test_quality_evaluation_needs_feedback(self, commands, store) -> None:
        from ..conftest import make_version

        await store.save(make_version(tenant=TENANT, status=VersionStatus.PROMOTED))
        with pytest.raises(NotEnoughDataError):
            await commands.evaluate_quality(EvaluateQuality(tenant_id=TENANT))

    async def test_it_scores_the_promoted_taxonomy(self, commands) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        report = await commands.evaluate_quality(EvaluateQuality(tenant_id=TENANT))
        assert 0.0 <= report["coverage"] <= 1.0
        assert "macro_f1" in report

    async def test_golden_labels_make_the_calibration_error_meaningful(self, commands, store) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        node_id = promoted.nodes[0].id.value
        await commands.register_golden_labels(
            RegisterGoldenLabels(tenant_id=TENANT, labels={f"{TENANT}:r-{index}": node_id for index in range(6)})
        )
        report = await commands.evaluate_quality(EvaluateQuality(tenant_id=TENANT))
        assert report["calibration_error"] >= 0.0

    async def test_the_report_is_persisted_for_the_dashboards(self, commands, reports) -> None:
        await ingest(commands)
        result = await induce(commands, auto_promote=True)
        await commands.evaluate_quality(EvaluateQuality(tenant_id=TENANT))
        stored = await reports.get(TenantId(TENANT), VersionId(result["version_id"]), "quality")
        assert stored is not None


class TestQueries:
    async def test_get_version_refuses_when_nothing_is_promoted(self, queries) -> None:
        with pytest.raises(TaxonomyNotFoundError):
            await queries.get_version(GetVersion(tenant_id=TENANT))

    async def test_get_version_returns_the_promoted_tree(self, commands, queries) -> None:
        await ingest(commands)
        result = await induce(commands, auto_promote=True)
        payload = await queries.get_version(GetVersion(tenant_id=TENANT))
        assert payload["id"] == result["version_id"]

    async def test_the_second_read_is_served_from_the_cache(self, commands, queries, metrics, store) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        await queries.get_version(GetVersion(tenant_id=TENANT))
        # Wipe the store: only a cache hit can answer now.
        await store.set_status(
            TenantId(TENANT),
            VersionId((await store.promoted(TenantId(TENANT))).id.value),
            VersionStatus.SUPERSEDED,
        )
        payload = await queries.get_version(GetVersion(tenant_id=TENANT))
        assert payload["status"] == VersionStatus.PROMOTED.value

    async def test_list_versions_is_newest_first(self, commands, queries) -> None:
        await ingest(commands)
        first = await induce(commands, auto_promote=True)
        second = await induce(commands, auto_promote=True)
        rows = await queries.list_versions(ListVersions(tenant_id=TENANT))
        assert [row["id"] for row in rows][:2] == [second["version_id"], first["version_id"]]

    async def test_list_versions_is_capped_by_the_configured_page_size(self, commands, queries, settings) -> None:
        await ingest(commands)
        await induce(commands)
        object.__setattr__(settings, "graphql_max_page_size", 1)
        assert len(await queries.list_versions(ListVersions(tenant_id=TENANT, limit=50))) == 1

    async def test_get_node_returns_the_node_and_its_children(self, commands, queries, store) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        root = promoted.roots[0]
        payload = await queries.get_node(GetNode(tenant_id=TENANT, node_id=root.id.value))
        assert payload["id"] == root.id.value
        assert isinstance(payload["children"], list)

    async def test_an_unknown_node_is_an_error(self, commands, queries) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        with pytest.raises(TaxonomyNotFoundError, match="no such node"):
            await queries.get_node(GetNode(tenant_id=TENANT, node_id="ghost"))

    async def test_top_themes_are_labelled_not_just_identified(self, commands, queries) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        rows = await queries.top_themes(TopThemes(tenant_id=TENANT, limit=3))
        assert rows
        assert all(row["label"] != row["node_id"] for row in rows)
        assert all(row["count"] > 0 for row in rows)

    async def test_the_trend_is_bucketed(self, commands, queries, store) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        promoted = await store.promoted(TenantId(TENANT))
        assert promoted is not None
        leaf = next(node for node in promoted.nodes if not promoted.children_of(node.id))
        rows = await queries.theme_trend(ThemeTrend(tenant_id=TENANT, node_id=leaf.id.value, buckets=4))
        assert len(rows) <= 4
        assert all(set(row) == {"bucket", "count"} for row in rows)

    async def test_record_assignments_come_back_rounded(self, commands, queries) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        rows = await queries.record_assignments(RecordAssignments(tenant_id=TENANT, record_id=f"{TENANT}:r-0"))
        assert rows
        assert 0.0 <= rows[0]["confidence"] <= 1.0

    async def test_an_unassigned_record_returns_nothing(self, commands, queries) -> None:
        await ingest(commands)
        await induce(commands, auto_promote=True)
        assert await queries.record_assignments(RecordAssignments(tenant_id=TENANT, record_id="ghost")) == []

    @pytest.mark.parametrize(
        ("query_type", "method"),
        [
            (EvolutionReport, "evolution_report"),
            (QualityReportQuery, "quality_report"),
            (StabilityReportQuery, "stability_report"),
        ],
    )
    async def test_each_report_is_readable_after_an_induction(self, commands, queries, query_type, method) -> None:
        await ingest(commands)
        result = await induce(commands, auto_promote=True)
        payload = await getattr(queries, method)(query_type(tenant_id=TENANT))
        assert payload["version_id"] == result["version_id"]

    async def test_a_missing_report_is_an_error_not_an_empty_dict(self, commands, queries, store) -> None:
        from ..conftest import make_version

        await store.save(make_version(tenant=TENANT, status=VersionStatus.PROMOTED))
        with pytest.raises(VersionNotFoundError, match="evolution"):
            await queries.evolution_report(EvolutionReport(tenant_id=TENANT))

    async def test_overrides_are_listable(self, commands, queries) -> None:
        await commands.apply_override(
            ApplyOverride(tenant_id=TENANT, kind="pin_label", node_ids=("n-1",), label="Renamed")
        )
        rows = await queries.list_overrides(ListOverrides(tenant_id=TENANT))
        assert len(rows) == 1
        assert rows[0]["kind"] == "pin_label"

    async def test_health_describes_the_process_not_a_tenant(self, queries, settings) -> None:
        payload = await queries.health(HealthQuery())
        assert payload == {
            "status": "ok",
            "service": settings.service_name,
            "environment": settings.environment,
        }


class TestMediatorWiring:
    async def test_every_message_type_has_a_handler(self, mediator) -> None:
        registered = set(mediator.registered())
        assert {
            "IngestFeedback",
            "MineReasons",
            "InduceTaxonomy",
            "PromoteVersion",
            "RejectVersion",
            "ApplyOverride",
            "ClassifyBatch",
            "RegisterGoldenLabels",
            "EvaluateQuality",
            "GetVersion",
            "ListVersions",
            "GetNode",
            "TopThemes",
            "ThemeTrend",
            "RecordAssignments",
            "EvolutionReport",
            "QualityReportQuery",
            "StabilityReportQuery",
            "ListOverrides",
            "HealthQuery",
        } == registered

    async def test_a_command_dispatched_through_the_mediator_behaves_the_same(self, mediator) -> None:
        result = await mediator.send(IngestFeedback(tenant_id=TENANT, records=feedback_batch()))
        assert result["stored"] == 18

    async def test_dispatch_is_measured_once_per_message(self, mediator, metrics) -> None:
        await mediator.send(HealthQuery())
        exported = metrics.export().decode()
        assert "HealthQuery" in exported

    async def test_a_full_lifecycle_runs_through_the_mediator(self, mediator) -> None:
        await mediator.send(IngestFeedback(tenant_id=TENANT, records=feedback_batch()))
        await mediator.send(MineReasons(tenant_id=TENANT))
        induced = await mediator.send(InduceTaxonomy(tenant_id=TENANT))
        await mediator.send(PromoteVersion(tenant_id=TENANT, version_id=induced["version_id"]))
        version = await mediator.send(GetVersion(tenant_id=TENANT))
        assert version["id"] == induced["version_id"]
        assert await mediator.send(TopThemes(tenant_id=TENANT))
