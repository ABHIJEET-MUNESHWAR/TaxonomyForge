"""The GraphQL surface, executed against the real schema.

These tests call `schema.execute` with a context built from the same mediator the
ASGI app uses, so they exercise every resolver, every shape helper and the domain
error mapping - without a socket. Transport concerns (middleware, probes, HTTP
status codes) are covered separately in `test_app.py`.
"""

from __future__ import annotations

import json

import pytest

from taxonomyforge.api.context import Context
from taxonomyforge.api.mappers import SENTINEL, clean_mapping, json_scalar, optional_float, safe_float
from taxonomyforge.api.schema import schema

from ..conftest import THEMES

TENANT = "acme"


@pytest.fixture
def context(mediator, settings) -> Context:
    return Context(mediator=mediator, settings=settings)


async def run(context: Context, query: str, **variables):
    result = await schema.execute(query, variable_values=variables or None, context_value=context)
    return result


async def run_ok(context: Context, query: str, **variables) -> dict:
    result = await run(context, query, **variables)
    assert result.errors is None, result.errors
    assert result.data is not None
    return result.data


INGEST = """
mutation Ingest($tenant: String!, $records: [FeedbackRecordInput!]!) {
  ingestFeedback(tenantId: $tenant, records: $records) {
    tenantId submitted stored duplicates
  }
}
"""

INDUCE = """
mutation Induce($tenant: String!, $auto: Boolean!) {
  induceTaxonomy(tenantId: $tenant, autoPromote: $auto) {
    tenantId versionId status nodes depth k silhouette coverage abstainRate
    macroF1 gateOutcome
    stability { idRetention labelChurn adjustedRandIndex meanCentroidDrift retained renamed new deprecated }
    payload
  }
}
"""


def records(themes: tuple[str, ...] = ("export", "billing", "crash")) -> list[dict]:
    rows: list[dict] = []
    index = 0
    for theme in themes:
        for text in THEMES[theme]:
            rows.append({"externalId": f"r-{index}", "text": text, "source": "support_ticket"})
            index += 1
    return rows


async def seed(context: Context, *, auto: bool = True) -> dict:
    await run_ok(context, INGEST, tenant=TENANT, records=records())
    data = await run_ok(context, INDUCE, tenant=TENANT, auto=auto)
    return data["induceTaxonomy"]


class TestSchemaShape:
    def test_every_query_field_is_exposed(self) -> None:
        fields = set(schema.as_str().split("type Query {")[1].split("}")[0].split())
        for name in (
            "version(",
            "versions(",
            "node(",
            "topThemes(",
            "themeTrend(",
            "recordAssignments(",
            "evolutionReport(",
            "qualityReport(",
            "stabilityReport(",
            "overrides(",
            "health:",
        ):
            assert any(item.startswith(name.rstrip("(:")) for item in fields), name

    def test_every_mutation_is_exposed(self) -> None:
        block = schema.as_str().split("type Mutation {")[1].split("\n}")[0]
        for name in (
            "ingestFeedback",
            "induceTaxonomy",
            "promoteVersion",
            "rejectVersion",
            "applyOverride",
            "classifyBatch",
            "registerGoldenLabels",
            "evaluateQuality",
        ):
            assert name in block

    def test_the_schema_documents_itself(self) -> None:
        rendered = schema.as_str()
        assert "Idempotent on" in rendered
        assert "replayed on every future retrain" in rendered


class TestIngestAndInduce:
    async def test_ingest_reports_what_it_stored(self, context) -> None:
        data = await run_ok(context, INGEST, tenant=TENANT, records=records())
        assert data["ingestFeedback"] == {
            "tenantId": TENANT,
            "submitted": 18,
            "stored": 18,
            "duplicates": 0,
        }

    async def test_a_replayed_batch_is_all_duplicates(self, context) -> None:
        await run_ok(context, INGEST, tenant=TENANT, records=records())
        data = await run_ok(context, INGEST, tenant=TENANT, records=records())
        assert data["ingestFeedback"]["stored"] == 0

    async def test_induction_returns_the_full_summary(self, context) -> None:
        induced = await seed(context)
        assert induced["status"] == "promoted"
        assert induced["nodes"] > 0
        assert induced["gateOutcome"] in {"pass", "warn"}
        assert 0.0 <= induced["coverage"] <= 1.0
        assert induced["stability"]["idRetention"] == 1.0

    async def test_the_raw_payload_travels_as_a_json_scalar(self, context) -> None:
        induced = await seed(context)
        payload = json.loads(induced["payload"])
        assert payload["saga"]["failed"] is None
        assert len(payload["saga"]["completed"]) == 10

    async def test_an_empty_batch_is_a_typed_client_error(self, context) -> None:
        result = await run(context, INGEST, tenant=TENANT, records=[])
        assert result.errors is not None
        assert result.errors[0].extensions["code"] == "VALIDATION_ERROR"
        assert result.errors[0].extensions["retryable"] is False

    async def test_inducing_without_data_reports_what_is_missing(self, context) -> None:
        result = await run(context, INDUCE, tenant=TENANT, auto=False)
        assert result.errors is not None
        error = result.errors[0]
        assert error.extensions["code"] == "NOT_ENOUGH_DATA"
        assert error.extensions["details"]["need"] == 12

    async def test_an_explicit_k_range_reaches_the_service(self, context) -> None:
        await run_ok(context, INGEST, tenant=TENANT, records=records())
        data = await run_ok(
            context,
            """
            mutation { induceTaxonomy(tenantId: "acme", kMin: 3, kMax: 3) { k status } }
            """,
        )
        assert data["induceTaxonomy"] == {"k": 3, "status": "candidate"}


class TestVersionQueries:
    async def test_version_returns_the_promoted_tree(self, context) -> None:
        induced = await seed(context)
        data = await run_ok(
            context,
            """
            query { version(tenantId: "acme") {
              id tenantId status size depth createdAt parentVersionId
              nodes { id label description parentId level size versionId origin }
            } }
            """,
        )
        version = data["version"]
        assert version["id"] == induced["versionId"]
        assert version["tenantId"] == TENANT
        assert len(version["nodes"]) == version["size"]
        assert all(node["origin"] for node in version["nodes"])

    async def test_an_unknown_tenant_gets_a_typed_not_found(self, context) -> None:
        result = await run(context, 'query { version(tenantId: "ghost") { id } }')
        assert result.errors is not None
        assert result.errors[0].extensions["code"] == "TAXONOMY_NOT_FOUND"

    async def test_versions_lists_summaries_newest_first(self, context) -> None:
        first = await seed(context)
        second = await run_ok(context, INDUCE, tenant=TENANT, auto=True)
        data = await run_ok(
            context,
            'query { versions(tenantId: "acme", limit: 5) { id status nodes depth createdAt parentVersionId } }',
        )
        ids = [row["id"] for row in data["versions"]]
        assert ids[:2] == [second["induceTaxonomy"]["versionId"], first["versionId"]]

    async def test_node_returns_the_node_and_its_children(self, context) -> None:
        await seed(context)
        version = await run_ok(context, 'query { version(tenantId: "acme") { nodes { id } } }')
        node_id = version["version"]["nodes"][0]["id"]
        data = await run_ok(
            context,
            'query Node($id: String!) { node(tenantId: "acme", nodeId: $id) { '
            "node { id label } children { id label } } }",
            id=node_id,
        )
        assert data["node"]["node"]["id"] == node_id
        assert isinstance(data["node"]["children"], list)

    async def test_an_unknown_node_is_a_typed_error(self, context) -> None:
        await seed(context)
        result = await run(context, 'query { node(tenantId: "acme", nodeId: "ghost") { node { id } } }')
        assert result.errors is not None
        assert result.errors[0].extensions["code"] == "TAXONOMY_NOT_FOUND"


class TestAnalyticsQueries:
    async def test_top_themes_are_ranked_and_labelled(self, context) -> None:
        await seed(context)
        data = await run_ok(context, 'query { topThemes(tenantId: "acme", limit: 3) { nodeId label count } }')
        themes = data["topThemes"]
        assert themes
        assert [row["count"] for row in themes] == sorted((row["count"] for row in themes), reverse=True)

    async def test_the_trend_comes_back_bucketed(self, context) -> None:
        await seed(context)
        themes = await run_ok(context, 'query { topThemes(tenantId: "acme", limit: 1) { nodeId } }')
        node_id = themes["topThemes"][0]["nodeId"]
        data = await run_ok(
            context,
            'query T($id: String!) { themeTrend(tenantId: "acme", nodeId: $id, buckets: 4) { bucket count } }',
            id=node_id,
        )
        assert len(data["themeTrend"]) <= 4

    async def test_record_assignments_expose_confidence(self, context) -> None:
        await seed(context)
        data = await run_ok(
            context,
            'query { recordAssignments(tenantId: "acme", recordId: "acme:r-0") '
            "{ recordId nodeId rawScore confidence abstained } }",
        )
        rows = data["recordAssignments"]
        assert rows
        assert 0.0 <= rows[0]["confidence"] <= 1.0

    async def test_an_unknown_record_returns_an_empty_list_not_an_error(self, context) -> None:
        await seed(context)
        data = await run_ok(context, 'query { recordAssignments(tenantId: "acme", recordId: "ghost") { nodeId } }')
        assert data["recordAssignments"] == []


class TestReportQueries:
    async def test_the_evolution_report_is_a_json_payload(self, context) -> None:
        induced = await seed(context)
        data = await run_ok(context, 'query { evolutionReport(tenantId: "acme") { versionId payload } }')
        assert data["evolutionReport"]["versionId"] == induced["versionId"]
        assert "counts" in json.loads(data["evolutionReport"]["payload"])

    async def test_the_quality_report_carries_the_scores(self, context) -> None:
        await seed(context)
        data = await run_ok(context, 'query { qualityReport(tenantId: "acme") { versionId payload } }')
        payload = json.loads(data["qualityReport"]["payload"])
        assert "macro_f1" in payload
        assert "coverage" in payload

    async def test_the_stability_report_is_typed_not_json(self, context) -> None:
        await seed(context)
        data = await run_ok(
            context,
            'query { stabilityReport(tenantId: "acme") '
            "{ idRetention labelChurn adjustedRandIndex meanCentroidDrift retained renamed new deprecated } }",
        )
        stability = data["stabilityReport"]
        assert stability["idRetention"] == 1.0
        assert stability["new"] >= 1

    async def test_a_report_for_an_unknown_version_is_a_typed_error(self, context) -> None:
        await seed(context)
        result = await run(context, 'query { qualityReport(tenantId: "acme", versionId: "ghost") { versionId } }')
        assert result.errors is not None
        assert result.errors[0].extensions["code"] == "TAXONOMY_NOT_FOUND"


class TestLifecycleMutations:
    async def test_promote_moves_a_candidate_into_service(self, context) -> None:
        induced = await seed(context, auto=False)
        data = await run_ok(
            context,
            'mutation P($id: String!) { promoteVersion(tenantId: "acme", versionId: $id) '
            "{ tenantId versionId status } }",
            id=induced["versionId"],
        )
        assert data["promoteVersion"]["status"] == "promoted"

    async def test_promoting_an_unknown_version_is_a_typed_error(self, context) -> None:
        result = await run(context, 'mutation { promoteVersion(tenantId: "acme", versionId: "ghost") { status } }')
        assert result.errors is not None
        assert result.errors[0].extensions["code"] == "VERSION_NOT_FOUND"

    async def test_reject_records_a_reason(self, context) -> None:
        induced = await seed(context, auto=False)
        data = await run_ok(
            context,
            'mutation R($id: String!) { rejectVersion(tenantId: "acme", versionId: $id, reason: "bad labels") '
            "{ versionId status } }",
            id=induced["versionId"],
        )
        assert data["rejectVersion"]["status"] == "rejected"

    async def test_promoting_a_rejected_version_needs_force(self, context) -> None:
        induced = await seed(context, auto=False)
        await run_ok(
            context,
            'mutation R($id: String!) { rejectVersion(tenantId: "acme", versionId: $id) { status } }',
            id=induced["versionId"],
        )
        blocked = await run(
            context,
            'mutation P($id: String!) { promoteVersion(tenantId: "acme", versionId: $id) { status } }',
            id=induced["versionId"],
        )
        assert blocked.errors is not None
        assert blocked.errors[0].extensions["code"] == "VALIDATION_ERROR"

        forced = await run_ok(
            context,
            'mutation P($id: String!) { promoteVersion(tenantId: "acme", versionId: $id, force: true) { status } }',
            id=induced["versionId"],
        )
        assert forced["promoteVersion"]["status"] == "promoted"


class TestOverrideAndClassifyMutations:
    async def test_an_override_is_recorded_and_applied(self, context) -> None:
        await seed(context)
        version = await run_ok(context, 'query { version(tenantId: "acme") { nodes { id } } }')
        node_id = version["version"]["nodes"][0]["id"]
        data = await run_ok(
            context,
            'mutation O($id: String!) { applyOverride(tenantId: "acme", kind: "pin_label", '
            'nodeIds: [$id], label: "Export Failures") { overrideId kind applied } }',
            id=node_id,
        )
        assert data["applyOverride"]["kind"] == "pin_label"
        assert data["applyOverride"]["applied"] == 1

    async def test_an_unknown_override_kind_is_a_typed_error(self, context) -> None:
        result = await run(context, 'mutation { applyOverride(tenantId: "acme", kind: "teleport") { overrideId } }')
        assert result.errors is not None
        assert result.errors[0].extensions["code"] == "VALIDATION_ERROR"

    async def test_overrides_are_listable_after_being_applied(self, context) -> None:
        await seed(context)
        version = await run_ok(context, 'query { version(tenantId: "acme") { nodes { id } } }')
        await run_ok(
            context,
            'mutation O($id: String!) { applyOverride(tenantId: "acme", kind: "pin_label", '
            'nodeIds: [$id], label: "Pinned", author: "dana", note: "reviewed") { overrideId } }',
            id=version["version"]["nodes"][0]["id"],
        )
        data = await run_ok(
            context,
            'query { overrides(tenantId: "acme") { id kind author createdAt nodeIds recordId label note } }',
        )
        assert len(data["overrides"]) == 1
        assert data["overrides"][0]["author"] == "dana"
        assert data["overrides"][0]["note"] == "reviewed"

    async def test_classify_returns_decisions_with_candidates(self, context) -> None:
        await seed(context)
        data = await run_ok(
            context,
            """
            mutation { classifyBatch(tenantId: "acme", texts: ["my csv export of a large report timed out"]) {
              versionId abstainRate
              decisions { recordId nodeId confidence margin abstained candidates { nodeId label score } }
            } }
            """,
        )
        decision = data["classifyBatch"]["decisions"][0]
        assert decision["recordId"] == "adhoc-0"
        assert decision["candidates"]

    async def test_classify_without_a_taxonomy_is_a_typed_error(self, context) -> None:
        result = await run(context, 'mutation { classifyBatch(tenantId: "acme", texts: ["x"]) { versionId } }')
        assert result.errors is not None
        assert result.errors[0].extensions["code"] == "TAXONOMY_NOT_FOUND"

    async def test_golden_labels_are_registered_through_the_graph(self, context) -> None:
        data = await run_ok(
            context,
            """
            mutation { registerGoldenLabels(tenantId: "acme", labels: [
              {recordId: "acme:r-0", nodeId: "n-1"},
              {recordId: "acme:r-1", nodeId: "n-1"}
            ]) { tenantId registered } }
            """,
        )
        assert data["registerGoldenLabels"]["registered"] == 2

    async def test_quality_can_be_re_evaluated_on_demand(self, context) -> None:
        await seed(context)
        data = await run_ok(context, 'mutation { evaluateQuality(tenantId: "acme") { versionId payload } }')
        assert "macro_f1" in json.loads(data["evaluateQuality"]["payload"])


class TestHealthField:
    async def test_health_is_answerable_through_the_graph(self, context, settings) -> None:
        data = await run_ok(context, "query { health { status service environment } }")
        assert data["health"] == {
            "status": "ok",
            "service": settings.service_name,
            "environment": settings.environment,
        }


class TestMappers:
    def test_a_missing_optional_float_becomes_the_sentinel(self) -> None:
        assert optional_float(None) == SENTINEL
        assert optional_float(0.0) == 0.0

    @pytest.mark.parametrize(("value", "expected"), [(1, 1.0), ("2.5", 2.5), (None, 0.0), ("x", 0.0)])
    def test_safe_float_defaults_instead_of_raising(self, value, expected) -> None:
        assert safe_float(value) == expected

    def test_nan_is_treated_as_missing(self) -> None:
        assert safe_float(float("nan")) == 0.0
        assert safe_float(float("nan"), default=-1.0) == -1.0

    def test_clean_mapping_recurses_through_nested_structures(self) -> None:
        cleaned = clean_mapping({"a": {"b": 1}, "c": [{"d": 2}, 3], "e": (4,)})
        assert cleaned == {"a": {"b": 1}, "c": [{"d": 2}, 3], "e": [4]}

    def test_json_scalar_renders_unserialisable_values_as_strings(self) -> None:
        from datetime import UTC, datetime

        payload = json_scalar({"when": datetime(2024, 1, 1, tzinfo=UTC)})
        assert json.loads(payload)["when"].startswith("2024-01-01")

    def test_json_scalar_passes_non_mappings_through(self) -> None:
        assert json.loads(json_scalar([1, 2, 3])) == [1, 2, 3]
