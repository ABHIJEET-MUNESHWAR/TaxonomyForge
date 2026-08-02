"""Value objects, invariants and the vector algebra everything else stands on."""

from __future__ import annotations

import math
from datetime import UTC, datetime

import pytest

from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.model import (
    Assignment,
    FeedbackRecord,
    NodeId,
    NodeOrigin,
    ReasonSpan,
    RecordId,
    SourceKind,
    TaxonomyNode,
    TaxonomyVersion,
    TenantId,
    Vector,
    VersionId,
    VersionStatus,
    can_transition,
    centroid_of,
    normalize_text,
)


class TestIdentifiers:
    def test_blank_identifier_is_rejected(self) -> None:
        for factory in (TenantId, RecordId, NodeId, VersionId):
            with pytest.raises(ValidationError):
                factory("   ")

    def test_identifiers_order_and_compare_by_value(self) -> None:
        assert TenantId("a") < TenantId("b")
        assert TenantId("a") == TenantId("a")
        assert sorted([NodeId("z"), NodeId("a")])[0] == NodeId("a")

    def test_identifier_is_hashable_so_it_can_key_a_dict(self) -> None:
        assert {TenantId("a"): 1}[TenantId("a")] == 1


class TestSourceKind:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("support_ticket", SourceKind.SUPPORT_TICKET),
            ("  CHAT ", SourceKind.CHAT),
            ("Review", SourceKind.REVIEW),
        ],
    )
    def test_parse_is_case_and_whitespace_insensitive(self, raw: str, expected: SourceKind) -> None:
        assert SourceKind.parse(raw) is expected

    def test_unknown_source_names_the_valid_options(self) -> None:
        with pytest.raises(ValidationError) as excinfo:
            SourceKind.parse("carrier_pigeon")
        assert "carrier_pigeon" in str(excinfo.value)


class TestVersionStatus:
    def test_promotion_path_is_allowed(self) -> None:
        assert can_transition(VersionStatus.DRAFT, VersionStatus.CANDIDATE)
        assert can_transition(VersionStatus.CANDIDATE, VersionStatus.PROMOTED)
        assert can_transition(VersionStatus.PROMOTED, VersionStatus.SUPERSEDED)

    def test_a_rejected_version_is_terminal(self) -> None:
        assert not can_transition(VersionStatus.REJECTED, VersionStatus.PROMOTED)

    def test_a_draft_cannot_skip_straight_to_promoted(self) -> None:
        assert not can_transition(VersionStatus.DRAFT, VersionStatus.PROMOTED)


class TestVector:
    def test_zero_vector_has_zero_norm_and_survives_normalisation(self) -> None:
        # The degenerate case: an empty document embeds to zeros, and normalising
        # it must not divide by zero anywhere downstream.
        zero = Vector.zeros(8)
        assert zero.norm == 0.0
        assert zero.normalized().as_list() == [0.0] * 8

    def test_cosine_of_identical_vectors_is_one(self) -> None:
        vector = Vector.of([1.0, 2.0, 3.0])
        assert vector.cosine(vector) == pytest.approx(1.0)

    def test_cosine_of_orthogonal_vectors_is_zero(self) -> None:
        assert Vector.of([1.0, 0.0]).cosine(Vector.of([0.0, 1.0])) == pytest.approx(0.0)

    def test_cosine_with_a_zero_vector_is_zero_not_nan(self) -> None:
        assert Vector.of([1.0, 0.0]).cosine(Vector.zeros(2)) == 0.0

    def test_distance_is_one_minus_cosine(self) -> None:
        left, right = Vector.of([1.0, 0.0]), Vector.of([0.0, 1.0])
        assert left.distance(right) == pytest.approx(1.0 - left.cosine(right))

    def test_dimension_mismatch_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Vector.of([1.0, 2.0]).cosine(Vector.of([1.0, 2.0, 3.0]))

    def test_normalized_vector_has_unit_norm(self) -> None:
        assert Vector.of([3.0, 4.0]).normalized().norm == pytest.approx(1.0)

    def test_non_finite_components_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Vector.of([1.0, math.nan])


class TestCentroid:
    def test_centroid_of_one_vector_points_the_same_way(self) -> None:
        # The centroid is re-normalised, so it keeps the direction (which is all
        # cosine similarity cares about) rather than the magnitude.
        result = centroid_of([Vector.of([1.0, 2.0])])
        assert result.cosine(Vector.of([1.0, 2.0])) == pytest.approx(1.0)
        assert result.norm == pytest.approx(1.0)

    def test_centroid_lies_between_its_inputs(self) -> None:
        left, right = Vector.of([0.0, 1.0]), Vector.of([1.0, 0.0])
        result = centroid_of([left, right])
        assert result.cosine(left) == pytest.approx(result.cosine(right))
        assert result.cosine(left) > left.cosine(right)

    def test_centroid_of_nothing_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            centroid_of([])


class TestNormalizeText:
    def test_whitespace_is_collapsed_but_case_is_preserved(self) -> None:
        # Case survives here on purpose: lowercasing belongs to tokenisation, and
        # doing it in the record would destroy the text an analyst reads back.
        assert normalize_text("  The   CSV\nExport  ") == "The CSV Export"

    def test_unicode_and_emoji_survive_normalisation(self) -> None:
        # Real feedback contains emoji and accents; they must not crash or vanish
        # into replacement characters.
        result = normalize_text("Café ☕ is broken")
        assert "Café" in result
        assert "☕" in result

    def test_nfkc_folds_full_width_characters(self) -> None:
        # Mobile IMEs emit full-width forms; two records a human calls identical
        # must embed identically.
        assert normalize_text("ＣＳＶ") == "CSV"

    def test_empty_input_gives_empty_output(self) -> None:
        assert normalize_text("   ") == ""


class TestFeedbackRecord:
    def test_blank_text_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            FeedbackRecord(
                id=RecordId("r1"),
                tenant_id=TenantId("acme"),
                text="   ",
                source=SourceKind.CHAT,
                created_at=datetime(2024, 1, 1, tzinfo=UTC),
            )

    def test_naive_timestamps_are_coerced_to_utc(self) -> None:
        record = FeedbackRecord(
            id=RecordId("r1"),
            tenant_id=TenantId("acme"),
            text="hello",
            source=SourceKind.CHAT,
            created_at=datetime(2024, 1, 1),
        )
        assert record.created_at.tzinfo is not None

    def test_long_but_legal_text_is_accepted(self) -> None:
        record = FeedbackRecord(
            id=RecordId("r1"),
            tenant_id=TenantId("acme"),
            text="word " * 2_000,
            source=SourceKind.CHAT,
            created_at=datetime(2024, 1, 1, tzinfo=UTC),
        )
        assert len(record.text) > 5_000

    def test_absurdly_long_text_is_rejected_rather_than_truncated(self) -> None:
        # Silently truncating would change the meaning of a record without
        # telling anyone; a 20k-character "ticket" is a bug upstream.
        with pytest.raises(ValidationError):
            FeedbackRecord(
                id=RecordId("r1"),
                tenant_id=TenantId("acme"),
                text="word " * 20_000,
                source=SourceKind.CHAT,
                created_at=datetime(2024, 1, 1, tzinfo=UTC),
            )


class TestReasonSpan:
    def test_a_span_must_have_a_positive_width(self) -> None:
        with pytest.raises(ValidationError):
            ReasonSpan(record_id=RecordId("r1"), text="x", start=5, end=5)

    def test_negative_offsets_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ReasonSpan(record_id=RecordId("r1"), text="x", start=-1, end=3)


class TestTaxonomyNode:
    def test_replace_returns_a_new_node_and_leaves_the_original_alone(self) -> None:
        node = TaxonomyNode(
            id=NodeId("n1"), label="Export fails", centroid=Vector.of([1.0]), version_id=VersionId("v1")
        )
        renamed = node.with_label("Export times out")
        assert node.label == "Export fails"
        assert renamed.label == "Export times out"
        assert renamed.id == node.id

    def test_a_node_without_a_parent_is_a_root(self) -> None:
        node = TaxonomyNode(id=NodeId("n1"), label="A", centroid=Vector.of([1.0]), version_id=VersionId("v1"))
        assert node.is_root

    def test_blank_label_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TaxonomyNode(id=NodeId("n1"), label="  ", centroid=Vector.of([1.0]), version_id=VersionId("v1"))

    def test_as_dict_is_json_ready(self) -> None:
        node = TaxonomyNode(
            id=NodeId("n1"),
            label="A",
            centroid=Vector.of([1.0]),
            version_id=VersionId("v1"),
            origin=NodeOrigin.CARRIED,
        )
        payload = node.as_dict()
        assert payload["origin"] == "carried"
        assert "centroid" not in payload  # centroids are internal, never exported


class TestTaxonomyVersion:
    def _node(self, node_id: str, parent: str | None = None) -> TaxonomyNode:
        return TaxonomyNode(
            id=NodeId(node_id),
            label=node_id,
            centroid=Vector.of([1.0]),
            version_id=VersionId("v1"),
            parent_id=NodeId(parent) if parent else None,
            level=1 if parent else 0,
        )

    def test_duplicate_node_ids_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TaxonomyVersion(
                id=VersionId("v1"),
                tenant_id=TenantId("acme"),
                nodes=(self._node("n1"), self._node("n1")),
            )

    def test_a_parent_outside_the_version_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TaxonomyVersion(id=VersionId("v1"), tenant_id=TenantId("acme"), nodes=(self._node("n1", parent="ghost"),))

    def test_a_version_cannot_be_its_own_parent(self) -> None:
        with pytest.raises(ValidationError):
            TaxonomyVersion(
                id=VersionId("v1"),
                tenant_id=TenantId("acme"),
                nodes=(),
                parent_version_id=VersionId("v1"),
            )

    def test_depth_and_roots_reflect_the_hierarchy(self) -> None:
        version = TaxonomyVersion(
            id=VersionId("v1"),
            tenant_id=TenantId("acme"),
            nodes=(self._node("root"), self._node("leaf", parent="root")),
        )
        assert version.depth == 2
        assert [node.id.value for node in version.roots] == ["root"]
        assert [node.id.value for node in version.children_of(NodeId("root"))] == ["leaf"]

    def test_empty_version_has_zero_depth(self) -> None:
        assert TaxonomyVersion(id=VersionId("v1"), tenant_id=TenantId("acme"), nodes=()).depth == 0

    def test_illegal_status_transition_is_rejected(self) -> None:
        version = TaxonomyVersion(
            id=VersionId("v1"), tenant_id=TenantId("acme"), nodes=(), status=VersionStatus.REJECTED
        )
        with pytest.raises(ValidationError):
            version.with_status(VersionStatus.PROMOTED)

    def test_setting_the_same_status_is_a_no_op(self) -> None:
        version = TaxonomyVersion(id=VersionId("v1"), tenant_id=TenantId("acme"), nodes=())
        assert version.with_status(VersionStatus.DRAFT).status is VersionStatus.DRAFT

    def test_node_lookup_misses_return_none(self) -> None:
        version = TaxonomyVersion(id=VersionId("v1"), tenant_id=TenantId("acme"), nodes=())
        assert version.node(NodeId("nope")) is None


class TestAssignment:
    def test_confidence_outside_the_unit_interval_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            Assignment(record_id=RecordId("r1"), node_id=NodeId("n1"), raw_score=0.5, confidence=1.5)

    def test_an_abstention_may_have_no_node(self) -> None:
        assignment = Assignment(record_id=RecordId("r1"), node_id=None, raw_score=0.1, confidence=0.1, abstained=True)
        assert assignment.node_id is None
