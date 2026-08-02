"""k-means, silhouette and the k sweep."""

from __future__ import annotations

import numpy as np
import pytest

from taxonomyforge.domain.cluster import (
    ClusterResult,
    kmeans,
    kmeans_plus_plus_init,
    select_k,
    silhouette,
)
from taxonomyforge.domain.errors import ConvergenceFailedError, NotEnoughDataError, ValidationError


def blobs(k: int = 3, per: int = 8, dim: int = 12, spread: float = 0.02) -> np.ndarray:
    """k tight, well-separated blobs on the unit sphere."""
    rng = np.random.default_rng(11)
    centres = np.eye(k, dim)
    rows = [centres[cluster] + rng.normal(0.0, spread, dim) for cluster in range(k) for _ in range(per)]
    matrix = np.array(rows)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class TestInit:
    def test_it_returns_k_distinct_seeds(self) -> None:
        seeds = kmeans_plus_plus_init(blobs(3, 8), 3, seed=1)
        assert seeds.shape[0] == 3
        assert len({tuple(row) for row in seeds}) == 3

    def test_it_is_deterministic_for_a_fixed_seed(self) -> None:
        matrix = blobs(3, 8)
        assert np.allclose(kmeans_plus_plus_init(matrix, 3, seed=5), kmeans_plus_plus_init(matrix, 3, seed=5))

    def test_identical_points_do_not_wedge_the_seeding(self) -> None:
        # Every squared distance is zero, so the sampling probabilities are 0/0.
        # The guard must fall back to uniform choice rather than raise.
        matrix = np.tile(np.array([1.0, 0.0, 0.0]), (6, 1))
        assert kmeans_plus_plus_init(matrix, 3, seed=1).shape == (3, 3)


class TestKmeans:
    def test_it_recovers_well_separated_blobs(self) -> None:
        result = kmeans(blobs(3, 8), 3, seed=1)
        assert sorted(result.sizes().values()) == [8, 8, 8]

    def test_it_converges_and_says_so(self) -> None:
        assert kmeans(blobs(3, 8), 3, seed=1).converged

    def test_it_is_deterministic_for_a_fixed_seed(self) -> None:
        matrix = blobs(3, 8)
        assert kmeans(matrix, 3, seed=4).labels == kmeans(matrix, 3, seed=4).labels

    def test_k_equal_to_one_puts_everything_together(self) -> None:
        result = kmeans(blobs(3, 4), 1, seed=1)
        assert set(result.labels) == {0}
        assert result.silhouette == 0.0

    def test_k_equal_to_n_gives_singleton_clusters(self) -> None:
        result = kmeans(blobs(2, 3), 6, seed=1)
        assert sorted(result.sizes().values()) == [1] * 6

    def test_all_identical_points_still_produce_k_clusters(self) -> None:
        # The re-seeding branch: without it this returns fewer centroids than
        # asked for and every downstream index is wrong.
        matrix = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (9, 1))
        result = kmeans(matrix, 3, seed=1)
        assert result.k == 3
        assert result.centroids.shape[0] == 3

    def test_members_and_sizes_agree(self) -> None:
        result = kmeans(blobs(3, 5), 3, seed=1)
        for cluster, size in result.sizes().items():
            assert len(result.members(cluster)) == size

    def test_as_dict_is_serialisable(self) -> None:
        payload = kmeans(blobs(2, 4), 2, seed=1).as_dict()
        assert payload["k"] == 2
        assert "silhouette" in payload

    def test_an_empty_matrix_is_not_enough_data(self) -> None:
        with pytest.raises(NotEnoughDataError):
            kmeans(np.zeros((0, 4)), 2)

    @pytest.mark.parametrize("k", [0, -3])
    def test_a_non_positive_k_is_rejected(self, k: int) -> None:
        with pytest.raises(ValidationError):
            kmeans(blobs(2, 3), k)

    def test_k_larger_than_n_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            kmeans(blobs(2, 2), 99)

    def test_a_one_dimensional_matrix_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            kmeans(np.array([1.0, 2.0, 3.0]), 2)

    def test_zero_iterations_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            kmeans(blobs(2, 3), 2, max_iterations=0)

    def test_strict_mode_fails_loudly_when_it_cannot_converge(self) -> None:
        # One iteration is never enough; the saga would rather fail than promote
        # a taxonomy fitted from a half-finished optimisation.
        with pytest.raises(ConvergenceFailedError):
            kmeans(blobs(4, 8), 4, seed=1, max_iterations=1, tolerance=1e-12, strict=True)

    def test_lenient_mode_returns_a_non_converged_result_instead(self) -> None:
        result = kmeans(blobs(4, 8), 4, seed=1, max_iterations=1, tolerance=1e-12)
        assert not result.converged


class TestSilhouette:
    def test_tight_separated_blobs_score_near_one(self) -> None:
        matrix = blobs(3, 8)
        assert silhouette(matrix, kmeans(matrix, 3, seed=1).labels) > 0.8

    def test_a_single_cluster_is_undefined_and_scores_zero(self) -> None:
        assert silhouette(blobs(2, 4), [0] * 8) == 0.0

    def test_every_point_its_own_cluster_scores_zero(self) -> None:
        assert silhouette(blobs(2, 3), list(range(6))) == 0.0

    def test_fewer_than_three_points_scores_zero(self) -> None:
        assert silhouette(np.eye(2, 4), [0, 1]) == 0.0

    def test_sub_sampling_kicks_in_above_the_cap_and_still_returns_a_score(self) -> None:
        matrix = blobs(3, 20)
        score = silhouette(matrix, kmeans(matrix, 3, seed=1).labels, cap=15, seed=3)
        assert -1.0 <= score <= 1.0


class TestSelectK:
    def test_it_finds_the_true_number_of_themes(self) -> None:
        assert select_k(blobs(3, 8), k_min=2, k_max=6, seed=1).best_k == 3

    def test_it_reports_a_score_for_every_k_it_tried(self) -> None:
        selection = select_k(blobs(3, 8), k_min=2, k_max=5, seed=1)
        assert [k for k, _score in selection.scores] == [2, 3, 4, 5]

    def test_ties_break_toward_the_smaller_k(self) -> None:
        # Identical points make every k score identically; the smaller taxonomy
        # wins because it is cheaper for a human to review.
        matrix = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (10, 1))
        assert select_k(matrix, k_min=2, k_max=5, seed=1).best_k == 2

    def test_k_max_is_clamped_to_the_number_of_points(self) -> None:
        selection = select_k(blobs(2, 2), k_min=2, k_max=50, seed=1)
        assert selection.best_k <= 4

    def test_two_points_collapse_to_a_single_cluster(self) -> None:
        # The silhouette is undefined below three points, so claiming two themes
        # would be a number invented out of nothing.
        assert select_k(np.eye(2, 5), k_min=2, k_max=4, seed=1).best_k == 1

    def test_an_empty_matrix_is_not_enough_data(self) -> None:
        with pytest.raises(NotEnoughDataError):
            select_k(np.zeros((0, 4)))

    def test_k_max_below_k_min_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            select_k(blobs(2, 4), k_min=5, k_max=2)

    def test_a_non_positive_k_min_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            select_k(blobs(2, 4), k_min=0)

    def test_as_dict_carries_the_sweep(self) -> None:
        payload = select_k(blobs(3, 6), k_min=2, k_max=4, seed=1).as_dict()
        assert payload["best_k"] == 3
        assert len(payload["scores"]) == 3


class TestClusterResult:
    def test_asking_for_an_unknown_cluster_returns_nothing(self) -> None:
        result = ClusterResult(
            labels=(0, 0, 1), centroids=np.eye(2, 4), inertia=0.0, iterations=1, silhouette=0.5, converged=True
        )
        assert result.members(9) == ()
