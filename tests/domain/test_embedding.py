"""Hashing embeddings: the deterministic, dependency-free vector layer."""

from __future__ import annotations

import numpy as np
import pytest

from taxonomyforge.domain.embedding import (
    DEFAULT_DIM,
    HashingEmbedder,
    centroid,
    cosine_matrix,
    features,
    from_matrix,
    l2_normalize,
    to_matrix,
)
from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.model import Vector


class TestFeatures:
    def test_word_and_character_features_are_both_produced(self) -> None:
        extracted = features("export")
        assert "w:export" in extracted
        assert any(key.startswith("c:") for key in extracted)

    def test_character_ngrams_can_be_switched_off(self) -> None:
        assert not any(key.startswith("c:") for key in features("export", char_ngrams=False))

    def test_empty_text_has_no_features(self) -> None:
        assert features("   ") == {}

    def test_character_ngrams_make_typos_partially_overlap(self) -> None:
        # "chekout" and "checkout" share almost no word features but plenty of
        # character ones, which is the whole reason char n-grams are here.
        left, right = features("checkout"), features("chekout")
        assert set(left) & set(right)


class TestHashingEmbedder:
    def test_encoding_is_deterministic_across_instances(self) -> None:
        one, two = HashingEmbedder(dim=64, seed=7), HashingEmbedder(dim=64, seed=7)
        assert one.encode("csv export fails").as_list() == two.encode("csv export fails").as_list()

    def test_a_different_seed_gives_a_different_projection(self) -> None:
        one, two = HashingEmbedder(dim=64, seed=1), HashingEmbedder(dim=64, seed=2)
        assert one.encode("csv export").as_list() != two.encode("csv export").as_list()

    def test_vectors_are_unit_length(self) -> None:
        assert HashingEmbedder(dim=64).encode("billing double charge").norm == pytest.approx(1.0)

    def test_empty_text_embeds_to_zero_rather_than_failing(self) -> None:
        # An all-stopword record is legitimate input; it must produce a usable
        # (if uninformative) vector instead of an exception.
        assert HashingEmbedder(dim=32).encode("   ").norm == 0.0

    def test_similar_texts_are_closer_than_unrelated_ones(self) -> None:
        embedder = HashingEmbedder(dim=DEFAULT_DIM)
        near = embedder.encode("the csv export failed")
        same = embedder.encode("csv export keeps failing")
        far = embedder.encode("billing charged my card twice")
        assert near.cosine(same) > near.cosine(far)

    def test_unicode_and_emoji_do_not_break_encoding(self) -> None:
        assert HashingEmbedder(dim=32).encode("Café ☕ crashed 🔥").dim == 32

    def test_batch_encoding_matches_single_encoding(self) -> None:
        embedder = HashingEmbedder(dim=32)
        batch = embedder.encode_batch(["one text", "another text"])
        assert batch[0].as_list() == embedder.encode("one text").as_list()

    def test_an_empty_batch_encodes_to_nothing(self) -> None:
        assert HashingEmbedder(dim=32).encode_batch([]) == ()

    def test_matrix_encoding_has_the_expected_shape(self) -> None:
        matrix = HashingEmbedder(dim=16).encode_matrix(["a b", "c d", "e f"])
        assert matrix.shape == (3, 16)

    def test_an_empty_matrix_still_has_the_right_width(self) -> None:
        # Downstream numpy code slices by column; a (0,) array would explode.
        assert HashingEmbedder(dim=16).encode_matrix([]).shape == (0, 16)

    def test_describe_reports_the_reproducibility_knobs(self) -> None:
        described = HashingEmbedder(dim=16, seed=5).describe()
        assert described["dim"] == 16
        assert described["seed"] == 5

    @pytest.mark.parametrize("dim", [0, -1])
    def test_a_non_positive_dimension_is_rejected(self, dim: int) -> None:
        with pytest.raises(ValidationError):
            HashingEmbedder(dim=dim)


class TestMatrixHelpers:
    def test_round_trip_through_a_matrix_preserves_values(self) -> None:
        vectors = (Vector.of([1.0, 0.0]), Vector.of([0.0, 1.0]))
        assert from_matrix(to_matrix(vectors))[0].as_list() == [1.0, 0.0]

    def test_to_matrix_rejects_ragged_input(self) -> None:
        with pytest.raises(ValidationError):
            to_matrix([Vector.of([1.0]), Vector.of([1.0, 2.0])])

    def test_to_matrix_of_nothing_is_an_empty_matrix(self) -> None:
        # Unlike `centroid_of`, an empty batch is a normal case here (a tenant
        # with no records), so it returns an empty matrix rather than raising.
        assert to_matrix([]).shape[0] == 0

    def test_l2_normalize_makes_every_row_unit_length(self) -> None:
        normalized = l2_normalize(np.array([[3.0, 4.0], [1.0, 0.0]]))
        assert np.allclose(np.linalg.norm(normalized, axis=1), 1.0)

    def test_l2_normalize_leaves_a_zero_row_alone(self) -> None:
        normalized = l2_normalize(np.array([[0.0, 0.0]]))
        assert np.all(np.isfinite(normalized))

    def test_cosine_matrix_of_a_set_with_itself_has_a_unit_diagonal(self) -> None:
        matrix = l2_normalize(np.array([[1.0, 0.0], [0.0, 1.0]]))
        assert np.allclose(np.diag(cosine_matrix(matrix, matrix)), 1.0)

    def test_centroid_of_a_matrix_is_unit_length(self) -> None:
        result = centroid(np.array([[1.0, 0.0], [0.0, 1.0]]))
        assert np.linalg.norm(result) == pytest.approx(1.0)

    def test_centroid_of_opposing_rows_is_the_zero_vector(self) -> None:
        # They cancel exactly; the guard must return zeros rather than NaN.
        result = centroid(np.array([[1.0, 0.0], [-1.0, 0.0]]))
        assert np.all(np.isfinite(result))
