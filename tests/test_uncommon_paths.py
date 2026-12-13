# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for branches that need unusual inputs or configuration.

These are the fallbacks and error paths that ordinary calls skip: degenerate
covariance matrices, chunklet-based RCA fitting, the chunked memory strategy,
and the arithmetic helpers' guards. Each is reached with the smallest input that
forces it rather than by monkeypatching, so the tests exercise the real code.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.learned.rca import RCADistance
from distmeasures.numeric.mahalanobis import MahalanobisDistance
from distmeasures.utils import memory_utils
from distmeasures.utils.math_utils import (
    is_positive_definite,
    safe_divide,
    safe_log,
    safe_log10,
)


class TestRCAChunklets:
    """RCA can be fitted from explicit chunklets instead of labels."""

    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(3)
        return rng.normal(size=(12, 3))

    LABELS = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 1, 2])

    def test_fit_from_explicit_chunklets(self, data):
        chunklets = [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
        model = RCADistance().fit(data, self.LABELS, chunklets=chunklets)
        assert model.C_ is not None
        assert model.C_.shape == (3, 3)

    def test_chunklet_fit_produces_usable_metric(self, data):
        model = RCADistance().fit(data, self.LABELS, chunklets=[[0, 1, 2], [3, 4, 5]])
        assert float(model.compute(data[0], data[1])) >= 0

    def test_singleton_chunklets_are_skipped(self, data):
        """A chunklet of one point contributes no within-class scatter."""
        model = RCADistance().fit(data, self.LABELS, chunklets=[[0], [1, 2, 3], [4]])
        assert np.all(np.isfinite(model.C_))

    def test_chunklets_override_labels(self, data):
        from_labels = RCADistance().fit(data, self.LABELS).C_
        from_chunklets = RCADistance().fit(
            data, self.LABELS, chunklets=[[0, 1, 2], [3, 4, 5]]).C_
        assert not np.allclose(from_labels, from_chunklets)

    def test_dimensionality_reduction_path(self, data):
        model = RCADistance(n_components=2).fit(data, self.LABELS)
        assert model.L_.shape[0] == 2


class TestMahalanobisCovariancePaths:

    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(5)
        return rng.normal(size=(20, 3))

    @pytest.mark.parametrize("estimator", ["empirical", "shrunk", "robust"])
    def test_each_covariance_estimator(self, data, estimator):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = get_distance("mahalanobis", data, cov_estimator=estimator,
                                  random_state=0)
        assert np.shape(result) == (20, 20)

    def test_regularization_is_applied(self, data):
        plain = get_distance("mahalanobis", data)
        regularized = get_distance("mahalanobis", data, regularization=1.0)
        assert not np.allclose(np.asarray(plain), np.asarray(regularized))

    def test_singular_covariance_falls_back_to_pseudo_inverse(self):
        """A duplicated feature makes the covariance singular."""
        base = np.random.default_rng(1).normal(size=(10, 2))
        singular = np.hstack([base, base[:, :1]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = get_distance("mahalanobis", singular)
        assert np.all(np.isfinite(result))
        assert any("singular" in str(w.message).lower() for w in caught)

    def test_return_cov_yields_the_matrix(self, data):
        result, cov = get_distance("mahalanobis", data, return_cov=True)
        assert cov.shape == (3, 3)
        assert np.shape(result) == (20, 20)

    def test_explicit_covariance_is_used(self, data):
        identity = np.eye(3)
        with_identity = get_distance("mahalanobis", data, cov=identity)
        euclidean = get_distance("euclidean", data)
        np.testing.assert_allclose(np.asarray(with_identity, dtype=float),
                                   np.asarray(euclidean, dtype=float), atol=1e-8)

    def test_one_dimensional_data_cannot_yield_covariance(self):
        metric = MahalanobisDistance()
        with pytest.raises(ValueError, match="Cannot estimate covariance"):
            metric._estimate_covariance(np.array([1.0, 2.0, 3.0]), "empirical", None)


class TestMathUtilGuards:

    def test_safe_log_rejects_non_positive_epsilon(self):
        with pytest.raises(ValueError, match="Epsilon must be positive"):
            safe_log(np.array([1.0]), epsilon=0.0)

    def test_safe_log10_rejects_non_positive_epsilon(self):
        with pytest.raises(ValueError, match="Epsilon must be positive"):
            safe_log10(np.array([1.0]), epsilon=-1.0)

    def test_safe_log_shifts_zeros_instead_of_returning_negative_infinity(self):
        assert np.isfinite(safe_log(np.array([0.0]))).all()

    def test_safe_divide_returns_zero_value_on_zero_denominator(self):
        np.testing.assert_array_equal(
            safe_divide(np.array([1.0, 2.0]), np.array([0.0, 2.0])),
            np.array([0.0, 1.0]))

    def test_safe_divide_broadcasts(self):
        result = safe_divide(np.array([[1.0], [2.0]]), np.array([2.0, 4.0]))
        assert result.shape == (2, 2)

    def test_safe_divide_scalar_returns_float(self):
        assert isinstance(safe_divide(1.0, 2.0), float)

    def test_is_positive_definite_accepts_definite(self):
        assert is_positive_definite(np.array([[2.0, 1.0], [1.0, 2.0]]))

    def test_is_positive_definite_rejects_singular(self):
        assert not is_positive_definite(np.array([[1.0, 1.0], [1.0, 1.0]]))

    def test_is_positive_definite_rejects_non_square(self):
        assert not is_positive_definite(np.array([[1.0, 2.0, 3.0]]))


class TestMemoryStrategy:

    def test_small_inputs_choose_broadcasting(self):
        strategy, _ = memory_utils.get_optimal_memory_strategy(10, 4, 1.0)
        assert strategy == "broadcasting"

    def test_large_inputs_choose_a_conservative_strategy(self):
        strategy, _ = memory_utils.get_optimal_memory_strategy(200_000, 500, 0.001)
        assert strategy in {"chunked", "memory_efficient"}

    def test_chunk_size_never_drops_below_one(self):
        assert memory_utils.calculate_optimal_chunk_size_advanced(10_000, 1_000, 1) >= 1

    def test_chunked_pairwise_matches_broadcasting(self):
        """The two strategies must agree; only their memory profile differs."""
        rng = np.random.default_rng(2)
        data = rng.random((12, 4))

        def euclidean_chunk(a, b):
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

        chunked = memory_utils.chunked_pairwise_computation(
            data, euclidean_chunk, chunk_size=3)
        reference = euclidean_chunk(data, data)
        np.testing.assert_allclose(chunked, reference, atol=1e-10)

    def test_available_memory_is_positive(self):
        assert memory_utils.get_available_memory() > 0
