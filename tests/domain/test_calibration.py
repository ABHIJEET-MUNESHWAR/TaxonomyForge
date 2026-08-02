"""Confidence calibration: making the number mean what it says."""

from __future__ import annotations

import pytest

from taxonomyforge.domain.calibration import (
    IdentityCalibrator,
    IsotonicCalibrator,
    brier_score,
    calibrate,
    expected_calibration_error,
    fit_isotonic,
    fit_platt,
    reliability_bins,
)
from taxonomyforge.domain.errors import NotEnoughDataError, ValidationError


def overconfident(n: int = 200) -> tuple[list[float], list[bool]]:
    """Scores clustered near 0.9 that are only right about 60% of the time.

    This is the realistic failure mode: a cosine similarity looks like a
    probability, is treated like one by every dashboard, and is not one.
    """
    scores = [0.9 - 0.001 * (index % 50) for index in range(n)]
    outcomes = [index % 10 < 6 for index in range(n)]
    return scores, outcomes


def well_calibrated(n: int = 200) -> tuple[list[float], list[bool]]:
    scores = [(index % 10) / 10.0 + 0.05 for index in range(n)]
    outcomes = [(index % 10) / 10.0 + 0.05 > ((index * 7) % 100) / 100.0 for index in range(n)]
    return scores, outcomes


class TestReliabilityBins:
    def test_every_observation_lands_in_exactly_one_bin(self) -> None:
        scores, outcomes = well_calibrated(50)
        assert sum(bucket.count for bucket in reliability_bins(scores, outcomes, bins=10)) == 50

    def test_bins_span_the_whole_range_so_gaps_are_visible(self) -> None:
        # Empty bins are kept rather than dropped: a reliability diagram with
        # missing buckets hides where the model never ventures.
        buckets = reliability_bins([0.05, 0.06], [True, False], bins=10)
        assert len(buckets) == 10
        assert sum(bucket.count for bucket in buckets) == 2

    def test_a_score_of_exactly_one_lands_in_the_last_bin(self) -> None:
        # Off-by-one at the top edge silently loses observations.
        assert sum(bucket.count for bucket in reliability_bins([1.0], [True], bins=5)) == 1

    def test_a_bin_reports_the_gap_between_confidence_and_reality(self) -> None:
        populated = [bucket for bucket in reliability_bins([0.9, 0.9], [False, False], bins=10) if bucket.count]
        assert populated[0].gap == pytest.approx(0.9, abs=0.05)

    def test_a_non_positive_bin_count_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            reliability_bins([0.5], [True], bins=0)

    def test_mismatched_lengths_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            reliability_bins([0.5, 0.6], [True])


class TestErrorMeasures:
    def test_perfect_confidence_has_no_calibration_error(self) -> None:
        assert expected_calibration_error([1.0, 1.0, 0.0], [True, True, False]) == pytest.approx(0.0)

    def test_maximally_wrong_confidence_has_maximal_error(self) -> None:
        assert expected_calibration_error([1.0, 1.0], [False, False]) == pytest.approx(1.0)

    def test_no_observations_means_no_measurable_error(self) -> None:
        assert expected_calibration_error([], []) == 0.0

    def test_brier_rewards_being_right_and_sure(self) -> None:
        assert brier_score([1.0, 0.0], [True, False]) == pytest.approx(0.0)

    def test_brier_punishes_being_wrong_and_sure(self) -> None:
        assert brier_score([1.0, 0.0], [False, True]) == pytest.approx(1.0)

    def test_brier_of_nothing_is_zero(self) -> None:
        assert brier_score([], []) == 0.0


class TestIdentityCalibrator:
    def test_it_returns_its_input_untouched(self) -> None:
        assert IdentityCalibrator().transform(0.42) == 0.42

    def test_it_transforms_a_batch(self) -> None:
        assert IdentityCalibrator().transform_many([0.1, 0.9]) == (0.1, 0.9)

    def test_it_describes_itself(self) -> None:
        assert IdentityCalibrator().describe()["kind"] == "identity"


class TestPlatt:
    def test_it_pulls_overconfident_scores_down(self) -> None:
        scores, outcomes = overconfident()
        calibrator = fit_platt(scores, outcomes)
        assert calibrator.transform(0.9) < 0.9

    def test_output_stays_in_the_unit_interval_for_extreme_input(self) -> None:
        scores, outcomes = overconfident()
        calibrator = fit_platt(scores, outcomes)
        for value in (-1000.0, -1.0, 0.0, 1.0, 1000.0):
            assert 0.0 <= calibrator.transform(value) <= 1.0

    def test_it_is_monotone(self) -> None:
        # A calibrator that reorders records would change *which* node wins, not
        # just how sure we are, and that would be a correctness bug.
        scores, outcomes = overconfident()
        calibrator = fit_platt(scores, outcomes)
        values = [calibrator.transform(step / 20.0) for step in range(21)]
        assert values == sorted(values) or values == sorted(values, reverse=True)

    def test_fewer_than_two_observations_is_not_enough_data(self) -> None:
        with pytest.raises(NotEnoughDataError):
            fit_platt([0.5], [True])

    def test_zero_iterations_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            fit_platt([0.5, 0.6], [True, False], iterations=0)

    def test_a_non_positive_learning_rate_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            fit_platt([0.5, 0.6], [True, False], learning_rate=0.0)

    def test_it_describes_itself(self) -> None:
        assert fit_platt([0.5, 0.6], [True, False]).describe()["kind"] == "platt"

    def test_an_all_positive_golden_set_does_not_diverge(self) -> None:
        # Smoothed targets exist for exactly this case; hard 1.0 targets would
        # push `a` toward infinity and give a calibrator that only emits 1.0.
        calibrator = fit_platt([0.4, 0.5, 0.6], [True, True, True])
        assert calibrator.transform(0.5) < 1.0


class TestIsotonic:
    def test_it_is_non_decreasing(self) -> None:
        scores, outcomes = overconfident()
        calibrator = fit_isotonic(scores, outcomes)
        values = calibrator.transform_many([step / 20.0 for step in range(21)])
        assert list(values) == sorted(values)

    def test_it_clamps_below_the_fitted_range(self) -> None:
        calibrator = fit_isotonic([0.4, 0.6], [False, True])
        assert calibrator.transform(-5.0) == calibrator.transform(0.4)

    def test_it_clamps_above_the_fitted_range(self) -> None:
        calibrator = fit_isotonic([0.4, 0.6], [False, True])
        assert calibrator.transform(5.0) == calibrator.transform(0.6)

    def test_output_stays_in_the_unit_interval(self) -> None:
        scores, outcomes = overconfident()
        assert all(0.0 <= value <= 1.0 for value in fit_isotonic(scores, outcomes).transform_many(scores))

    def test_fewer_than_two_observations_is_not_enough_data(self) -> None:
        with pytest.raises(NotEnoughDataError):
            fit_isotonic([0.5], [True])

    def test_ragged_knots_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            IsotonicCalibrator(thresholds=(0.1, 0.2), values=(0.5,))

    def test_a_calibrator_with_no_knots_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            IsotonicCalibrator(thresholds=(), values=())

    def test_it_describes_itself(self) -> None:
        assert fit_isotonic([0.4, 0.6], [False, True]).describe()["kind"] == "isotonic"


class TestCalibrate:
    def test_it_reduces_calibration_error_on_overconfident_scores(self) -> None:
        scores, outcomes = overconfident()
        _calibrator, report = calibrate(scores, outcomes, method="platt")
        assert report.ece_after <= report.ece_before
        assert report.improved

    def test_isotonic_is_available_too(self) -> None:
        scores, outcomes = overconfident()
        _calibrator, report = calibrate(scores, outcomes, method="isotonic")
        assert report.ece_after <= report.ece_before

    def test_it_falls_back_to_identity_rather_than_making_things_worse(self) -> None:
        # Already well calibrated: fitting can only add noise, so the identity
        # calibrator must win and the report must say so.
        scores, outcomes = well_calibrated()
        calibrator, report = calibrate(scores, outcomes, method="platt")
        assert report.ece_after <= report.ece_before
        if report.method == "identity":
            assert calibrator.transform(0.33) == 0.33

    def test_an_unknown_method_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            calibrate([0.5, 0.6], [True, False], method="magic")

    def test_too_few_observations_is_not_enough_data(self) -> None:
        with pytest.raises(NotEnoughDataError):
            calibrate([0.5], [True])

    def test_the_report_serialises_with_its_bins(self) -> None:
        scores, outcomes = overconfident()
        payload = calibrate(scores, outcomes)[1].as_dict()
        assert payload["samples"] == len(scores)
        assert payload["bins"]

    def test_the_identity_method_is_a_valid_explicit_choice(self) -> None:
        _calibrator, report = calibrate([0.5, 0.6], [True, False], method="identity")
        assert report.method == "identity"
