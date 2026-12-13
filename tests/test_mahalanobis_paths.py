# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for Mahalanobis' covariance, fallback and chunked paths.

The estimator fallbacks only run when scikit-learn is missing, which it is not
here, so those branches are reached by hiding the import rather than by
uninstalling anything.
"""

import builtins
import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.numeric.mahalanobis import MahalanobisDistance


@pytest.fixture
def data():
    return np.random.default_rng(21).normal(size=(15, 3))


@pytest.fixture
def hide_sklearn(monkeypatch):
    """Make `from sklearn.covariance import ...` raise ImportError."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("sklearn"):
            raise ImportError("sklearn hidden for this test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


class TestCovarianceEstimatorFallbacks:

    def test_shrunk_falls_back_to_empirical_without_sklearn(self, data, hide_sklearn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = get_distance("mahalanobis", data, cov_estimator="shrunk")
        assert np.all(np.isfinite(result))
        assert any("sklearn not available" in str(w.message) for w in caught)

    def test_robust_falls_back_to_empirical_without_sklearn(self, data, hide_sklearn):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = get_distance("mahalanobis", data, cov_estimator="robust")
        assert np.all(np.isfinite(result))
        assert any("sklearn not available" in str(w.message) for w in caught)

    def test_fallback_matches_the_empirical_estimator(self, data, hide_sklearn):
        fallen_back = np.asarray(get_distance("mahalanobis", data,
                                              cov_estimator="robust"), dtype=float)
        empirical = np.asarray(get_distance("mahalanobis", data,
                                            cov_estimator="empirical"), dtype=float)
        np.testing.assert_allclose(fallen_back, empirical, atol=1e-10)


class TestRegularization:

    def test_regularization_applied_to_a_supplied_covariance(self, data):
        plain = np.asarray(get_distance("mahalanobis", data, cov=np.eye(3)), dtype=float)
        nudged = np.asarray(get_distance("mahalanobis", data, cov=np.eye(3),
                                         regularization=1.0), dtype=float)
        assert not np.allclose(plain, nudged)

    def test_regularization_rescues_a_singular_covariance(self):
        base = np.random.default_rng(2).normal(size=(12, 2))
        singular = np.hstack([base, base[:, :1]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = get_distance("mahalanobis", singular, regularization=1e-3)
        assert np.all(np.isfinite(result))

    def test_pairwise_regularization(self, data):
        result = get_distance("mahalanobis", data, regularization=0.5)
        assert np.shape(result) == (15, 15)


class TestComputationModes:

    def test_point_to_point(self, data):
        assert float(get_distance("mahalanobis", data[0], data[1], cov=np.eye(3))) >= 0

    def test_point_to_array(self, data):
        assert np.shape(get_distance("mahalanobis", data[0], data, cov=np.eye(3))) == (15,)

    def test_array_to_point(self, data):
        assert np.shape(get_distance("mahalanobis", data, data[0], cov=np.eye(3))) == (15,)

    def test_array_to_array(self, data):
        assert np.shape(get_distance("mahalanobis", data, data, cov=np.eye(3))) == (15,)

    def test_identity_covariance_equals_euclidean(self, data):
        mahalanobis = np.asarray(get_distance("mahalanobis", data[0], data[1],
                                              cov=np.eye(3)), dtype=float)
        euclidean = np.asarray(get_distance("euclidean", data[0], data[1]), dtype=float)
        np.testing.assert_allclose(mahalanobis, euclidean, atol=1e-9)

    def test_single_feature_pairwise(self):
        """One feature leaves a 1x1 covariance, handled as its own case."""
        column = np.array([[1.0], [2.0], [3.0]])
        result = np.asarray(get_distance("mahalanobis", column), dtype=float)
        assert result.shape == (3, 3)
        np.testing.assert_allclose(np.diag(result), 0.0, atol=1e-12)

    def test_return_cov_on_a_single_feature(self):
        column = np.array([[1.0], [2.0], [3.0]])
        result, cov = get_distance("mahalanobis", column, return_cov=True)
        assert np.shape(result) == (3, 3)
        assert np.size(cov) == 1


class TestChunkedPairwise:

    def test_chunked_helper_matches_the_broadcast_result(self, data):
        """mahalanobis selects its strategy inside memory_utils rather than
        importing the chooser, so the chunked callback is driven directly."""
        broadcast = np.asarray(get_distance("mahalanobis", data), dtype=float)
        cov = np.cov(data, rowvar=False)
        metric = MahalanobisDistance()
        metric._current_cov_matrix = cov
        try:
            rows = [metric._point_to_array_mahalanobis_func(row, data) for row in data]
        finally:
            del metric._current_cov_matrix
        np.testing.assert_allclose(np.vstack(rows), broadcast, rtol=1e-9, atol=1e-9)

    def test_point_to_array_helper_needs_a_covariance(self):
        """The chunked callback reads the covariance the pairwise path stashes;
        calling it cold must say so rather than fail obscurely."""
        metric = MahalanobisDistance()
        with pytest.raises(RuntimeError, match="Covariance matrix not available"):
            metric._point_to_array_mahalanobis_func(np.array([1.0, 2.0]),
                                                 np.array([[1.0, 2.0], [3.0, 4.0]]))

    def test_helper_accepts_a_flat_point(self, data):
        metric = MahalanobisDistance()
        metric._current_cov_matrix = np.eye(3)
        try:
            result = metric._point_to_array_mahalanobis_func(data[0], data[:4])
        finally:
            del metric._current_cov_matrix
        assert np.shape(result) == (4,)


class TestInvalidUsage:

    def test_unknown_estimator_rejected(self, data):
        with pytest.raises(ValueError):
            get_distance("mahalanobis", data, cov_estimator="nonsense")

    def test_covariance_shape_must_match_features(self, data):
        with pytest.raises(ValueError):
            get_distance("mahalanobis", data, cov=np.eye(5))

    def test_one_dimensional_input_cannot_estimate_covariance(self):
        metric = MahalanobisDistance()
        with pytest.raises(ValueError, match="Cannot estimate covariance"):
            metric._estimate_covariance(np.array([1.0, 2.0, 3.0]), "empirical", None)
