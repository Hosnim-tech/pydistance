# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for the numeric, distribution and helper branches that remain.

These need a specific shape (a single row, a 1-D input, a single feature), a
degenerate value (a distribution with no overlap, a scalar covariance), or the
chunked callback driven on its own.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.numeric.seuclidean import StandardizedEuclideanDistance
from distmeasures.utils.categorical_utils import (
    categorical_summary_statistics,
    check_empty_categorical_inputs,
    compute_categorical_mismatches,
    count_missing_values,
    has_missing_values,
    validate_categorical_shapes_for_similarity,
)
from distmeasures.utils.math_utils import (
    cholesky_solve_distances,
    compute_pairwise_cholesky,
    safe_arccos,
    safe_log,
    validate_covariance_matrix,
)

DISTRIBUTIONS = ["bhattacharyya", "hellinger", "jeffrey", "jensen_shannon",
                 "kullback_leibler", "total_variation",
                 "vicis_symmetric_chi_square", "vicis_wave_hedges"]


@pytest.fixture
def probabilities():
    rng = np.random.default_rng(51)
    p = rng.random((5, 4)); p /= p.sum(axis=1, keepdims=True)
    q = rng.random((5, 4)); q /= q.sum(axis=1, keepdims=True)
    return p, q


class TestSeuclideanRemainingPaths:

    def test_point_to_point_estimates_from_the_pair(self):
        """With no V the two points themselves are the sample."""
        x = np.array([1.0, 5.0, 3.0])
        y = np.array([2.0, 4.0, 9.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.isfinite(float(get_distance("seuclidean", x, y)))

    def test_single_row_pairwise_is_zero(self):
        result = np.asarray(get_distance("seuclidean", np.array([[1.0, 2.0, 3.0]])),
                            dtype=float)
        assert result.shape == (1, 1)
        assert result[0, 0] == 0.0

    def test_chunked_callback_needs_a_variance_vector(self):
        metric = StandardizedEuclideanDistance()
        with pytest.raises(RuntimeError, match="Variance vector not available"):
            metric._point_to_array_distance_func(np.array([1.0, 2.0]),
                                                 np.array([[1.0, 2.0]]))

    def test_chunked_callback_matches_the_broadcast_result(self):
        rng = np.random.default_rng(52)
        data = rng.random((8, 3)) + 0.5
        variances = np.var(data, axis=0, ddof=0)
        broadcast = np.asarray(get_distance("seuclidean", data, V=variances),
                               dtype=float)
        metric = StandardizedEuclideanDistance()
        metric._current_V = variances
        try:
            rows = [metric._point_to_array_distance_func(row, data) for row in data]
        finally:
            del metric._current_V
        np.testing.assert_allclose(np.vstack(rows), broadcast, atol=1e-10)

    def test_chunked_callback_accepts_a_flat_point(self):
        metric = StandardizedEuclideanDistance()
        metric._current_V = np.ones(3)
        try:
            result = metric._point_to_array_distance_func(
                np.array([1.0, 2.0, 3.0]), np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
        finally:
            del metric._current_V
        assert np.shape(result) == (2,)

    def test_unrecognised_mode_falls_through_to_unit_variances(self):
        """_get_variances has no unknown-mode branch of its own; anything it
        does not recognise is treated as point-to-point: unit variances."""
        metric = StandardizedEuclideanDistance()
        with pytest.warns(UserWarning, match="Using unit variances"):
            v = metric._get_variances(np.ones((2, 2)), None, "no_such_mode", None, 0)
        np.testing.assert_array_equal(v, np.ones(2))


class TestDistributionDegenerateCases:

    @pytest.mark.parametrize("name", DISTRIBUTIONS)
    def test_disjoint_supports(self, name):
        """No overlap at all: several of these diverge to infinity, which is
        the right answer rather than an error."""
        p = np.array([1.0, 0.0, 0.0])
        q = np.array([0.0, 0.0, 1.0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = float(np.asarray(get_distance(name, p, q), dtype=float))
        assert not np.isnan(value)

    @pytest.mark.parametrize("name", DISTRIBUTIONS)
    def test_identical_distributions(self, name):
        p = np.array([0.25, 0.25, 0.5])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            value = float(np.asarray(get_distance(name, p, p), dtype=float))
        assert np.isfinite(value)

    @pytest.mark.parametrize("name", DISTRIBUTIONS)
    def test_single_row_pairwise(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(get_distance(name, np.array([[0.5, 0.5]])), dtype=float)
        assert result.shape == (1, 1)

    @pytest.mark.parametrize("name", DISTRIBUTIONS)
    def test_point_to_array_with_a_disjoint_row(self, name):
        point = np.array([1.0, 0.0, 0.0])
        array = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1 / 3, 1 / 3, 1 / 3]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.shape(get_distance(name, point, array)) == (3,)

    @pytest.mark.parametrize("name", DISTRIBUTIONS)
    def test_array_to_array_with_disjoint_rows(self, name, probabilities):
        p, q = probabilities
        disjoint_p = np.vstack([p, np.array([1.0, 0.0, 0.0, 0.0])])
        disjoint_q = np.vstack([q, np.array([0.0, 0.0, 0.0, 1.0])])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.shape(get_distance(name, disjoint_p, disjoint_q)) == (6,)

    @pytest.mark.parametrize("name", DISTRIBUTIONS)
    def test_pairwise_over_disjoint_rows(self, name):
        rows = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.shape(get_distance(name, rows)) == (3, 3)


class TestMathUtilsRemainingPaths:

    def test_safe_log_rejects_values_below_the_shift(self):
        with pytest.raises(ValueError, match="too negative"):
            safe_log(np.array([-5.0]), epsilon=1e-10)

    def test_safe_log_accepts_a_small_negative_within_the_shift(self):
        assert np.all(np.isfinite(safe_log(np.array([-1e-12]), epsilon=1e-6)))

    def test_cholesky_solve_with_a_scalar_covariance(self):
        """A single feature leaves a 1x1 system, solved directly."""
        result = cholesky_solve_distances(np.array([[4.0]]), np.array([[2.0], [4.0]]))
        np.testing.assert_allclose(result, [1.0, 4.0])

    def test_cholesky_solve_with_a_flat_difference(self):
        result = cholesky_solve_distances(np.array([[4.0]]), np.array([2.0]))
        assert float(result) == pytest.approx(1.0)

    def test_pairwise_cholesky_with_one_feature(self):
        column = np.array([[0.0], [2.0], [4.0]])
        result = compute_pairwise_cholesky(column, np.array([[4.0]]))
        assert result.shape == (3, 3)
        np.testing.assert_allclose(np.diag(result), 0.0, atol=1e-12)

    def test_pairwise_cholesky_matches_the_metric(self):
        rng = np.random.default_rng(53)
        data = rng.normal(size=(6, 3))
        cov = np.cov(data, rowvar=False)
        direct = compute_pairwise_cholesky(data, cov)
        via_metric = np.asarray(get_distance("mahalanobis", data, cov=cov), dtype=float)
        np.testing.assert_allclose(direct, via_metric, atol=1e-9)

    def test_covariance_must_be_two_dimensional(self):
        with pytest.raises(ValueError, match="2-dimensional"):
            validate_covariance_matrix(np.array([1.0, 2.0]), np.ones((3, 2)))

    def test_safe_arccos_rejects_a_malformed_range(self):
        with pytest.raises(ValueError, match="Invalid clip_range"):
            safe_arccos(np.array([0.5]), clip_range=(1.0, -1.0))

    def test_safe_arccos_clips_out_of_domain_values(self):
        assert np.all(np.isfinite(safe_arccos(np.array([-1.5, 0.0, 1.5]))))


class TestCategoricalHelpers:

    def test_empty_y_is_detected(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert check_empty_categorical_inputs(np.array([1, 2]), np.array([]))
        assert any("y is empty" in str(w.message) for w in caught)

    def test_mismatched_shapes_rejected(self):
        with pytest.raises(ValueError, match="must have same shape"):
            validate_categorical_shapes_for_similarity(np.zeros((2, 3)), np.zeros((2, 4)))

    def test_mismatch_count_excludes_missing(self):
        x = np.array([0, 1, 2, -1])
        y = np.array([0, 2, 2, 1])
        assert int(compute_categorical_mismatches(x, y)) == 1

    def test_summary_statistics_agree_with_their_parts(self):
        x = np.array([[0, 1, 2, -1], [1, 1, -1, 0]])
        y = np.array([[0, 2, 2, 1], [1, 0, 2, 0]])
        matches, mismatches, valid = categorical_summary_statistics(x, y)
        np.testing.assert_array_equal(matches + mismatches, valid)

    def test_missing_value_detection(self):
        assert has_missing_values(np.array([0, -1, 2]))
        assert not has_missing_values(np.array([0, 1, 2]))

    def test_missing_value_count(self):
        counts = count_missing_values(np.array([[0, -1, -1], [0, 1, 2]]))
        np.testing.assert_array_equal(counts, [2, 0])
