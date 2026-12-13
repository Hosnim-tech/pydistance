# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for metric-level branches that need a specific shape or option.

These reach the mode handlers, persistence round-trips, degenerate-denominator
warnings and the chunked memory strategy - all paths the family suites skip
because their inputs are always well-formed and small.
"""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.learned.kernel import KernelMahalanobisDistance
from distmeasures.numeric.seuclidean import StandardizedEuclideanDistance
from distmeasures.utils import memory_utils


@pytest.fixture
def numeric():
    rng = np.random.default_rng(17)
    return rng.random((6, 4)) + 0.5, rng.random((6, 4)) + 0.5


class TestSeuclideanModes:

    def test_point_to_point(self, numeric):
        x, y = numeric
        assert float(get_distance("seuclidean", x[0], y[0], V=np.ones(4))) >= 0

    def test_point_to_array(self, numeric):
        x, y = numeric
        assert np.shape(get_distance("seuclidean", x[0], y, V=np.ones(4))) == (6,)

    def test_array_to_point(self, numeric):
        x, y = numeric
        assert np.shape(get_distance("seuclidean", x, y[0], V=np.ones(4))) == (6,)

    def test_array_to_array(self, numeric):
        x, y = numeric
        assert np.shape(get_distance("seuclidean", x, y, V=np.ones(4))) == (6,)

    def test_pairwise(self, numeric):
        x, _ = numeric
        assert np.shape(get_distance("seuclidean", x, V=np.ones(4))) == (6, 6)

    def test_variances_estimated_when_v_omitted(self, numeric):
        x, y = numeric
        assert np.all(np.isfinite(np.asarray(get_distance("seuclidean", x, y), dtype=float)))

    def test_pairwise_estimates_variances_from_the_input(self, numeric):
        x, _ = numeric
        assert np.shape(get_distance("seuclidean", x)) == (6, 6)

    def test_point_to_array_estimates_from_the_array(self, numeric):
        x, y = numeric
        assert np.shape(get_distance("seuclidean", x[0], y)) == (6,)

    def test_single_row_pairwise(self):
        assert np.shape(get_distance("seuclidean", np.array([[1.0, 2.0]]))) == (1, 1)

    def test_zero_variance_warns(self):
        """A constant column has no spread to standardise by."""
        constant = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            get_distance("seuclidean", constant)
        assert caught

    def test_ddof_zero_is_accepted(self, numeric):
        x, y = numeric
        assert np.all(np.isfinite(
            np.asarray(get_distance("seuclidean", x, y, ddof=0), dtype=float)))

    def test_point_to_point_without_v_uses_unit_variances(self):
        """Two points are no sample to take a variance over: unit variances
        are used, with a warning, so the value equals the Euclidean one."""
        metric = StandardizedEuclideanDistance()
        with pytest.warns(UserWarning, match="Using unit variances"):
            v = metric._get_variances(np.ones(2), None, "point_to_point", None, 1)
        np.testing.assert_array_equal(v, np.ones(2))
        with pytest.warns(UserWarning, match="Using unit variances"):
            value = metric.compute(np.array([0.0, 0.0]), np.array([3.0, 4.0]))
        assert value == pytest.approx(5.0)

    def test_pairwise_estimates_from_the_single_array(self):
        """Pairwise without an explicit V estimates it from the one array,
        rather than falling through to the point-to-point branch and raising
        for the missing y."""
        metric = StandardizedEuclideanDistance()
        data = np.array([[1.0, 5.0], [3.0, 9.0], [5.0, 1.0]])
        np.testing.assert_allclose(
            metric._get_variances(data, None, "pairwise", None, 0),
            np.var(data, axis=0, ddof=0))


class TestKernelMahalanobisPaths:

    @pytest.fixture
    def fitted(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(24, 3))
        y = rng.integers(0, 2, 24)
        return KernelMahalanobisDistance().fit(X, y), X

    def test_point_to_point(self, fitted):
        model, X = fitted
        assert float(model.compute(X[0], X[1])) >= 0

    def test_point_to_array(self, fitted):
        model, X = fitted
        assert np.shape(model.compute(X[0], X[:5])) == (5,)

    def test_array_to_point(self, fitted):
        model, X = fitted
        assert np.shape(model.compute(X[:5], X[0])) == (5,)

    def test_pairwise(self, fitted):
        model, X = fitted
        assert np.shape(model.compute(X[:6])) == (6, 6)

    def test_transform_accepts_a_single_sample(self, fitted):
        model, X = fitted
        assert model.transform(X[0]).ndim in (1, 2)

    def test_save_and_load_round_trip(self, fitted):
        model, X = fitted
        expected = model.compute(X[0], X[1])
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "kernel.npz")
            model.save(path)
            restored = KernelMahalanobisDistance.load(path)
        assert float(restored.compute(X[0], X[1])) == pytest.approx(float(expected))

    def test_compute_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            KernelMahalanobisDistance().compute(np.array([1.0, 2.0]), np.array([3.0, 4.0]))

    def test_transform_before_fit_raises(self):
        with pytest.raises(RuntimeError):
            KernelMahalanobisDistance().transform(np.array([[1.0, 2.0]]))


class TestDegenerateBinaryDenominators:
    """Tables where a metric's denominator vanishes and it must warn."""

    @pytest.mark.parametrize("name", ["roger_tanimoto", "mountford", "cole",
                                      "sokal_sneath_i", "sokal_sneath_ii"])
    def test_all_zero_rows_do_not_raise(self, name):
        x = np.zeros((3, 4), dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            get_distance(name, x, x)
            get_distance(name, x)

    @pytest.mark.parametrize("name", ["roger_tanimoto", "mountford", "cole"])
    def test_all_one_rows_do_not_raise(self, name):
        x = np.ones((3, 4), dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            get_distance(name, x, x)
            get_distance(name, x)

    @pytest.mark.parametrize("name", ["roger_tanimoto", "mountford", "cole"])
    def test_point_to_array_on_degenerate_rows(self, name):
        x = np.zeros((3, 4), dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert np.shape(get_distance(name, x[0], x)) == (3,)

    def test_single_row_pairwise_returns_one_by_one(self):
        result = np.asarray(get_distance("roger_tanimoto", np.array([[1, 0, 1]])),
                            dtype=float)
        assert result.shape == (1, 1)


class TestChunkedStrategy:
    """Force the chunked path and check it agrees with broadcasting."""

    @pytest.mark.parametrize("name", ["jaccard", "canberra", "bray_curtis", "dice"])
    def test_forced_chunked_matches_broadcasting(self, name, monkeypatch):
        import importlib
        from distmeasures.registry import DISTANCE_REGISTRY
        module = importlib.import_module(DISTANCE_REGISTRY[name][0])
        rng = np.random.default_rng(6)
        data = (rng.integers(0, 2, (14, 6)) if name in {"jaccard", "dice"}
                else rng.random((14, 6)) + 0.5)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            broadcast = np.asarray(get_distance(name, data), dtype=float)
            monkeypatch.setattr(module, "get_optimal_memory_strategy",
                                lambda *a, **k: ("chunked", {}))
            chunked = np.asarray(get_distance(name, data), dtype=float)
        np.testing.assert_allclose(broadcast, chunked, rtol=1e-10, atol=1e-10)

    def test_chunked_helper_handles_a_single_chunk(self):
        rng = np.random.default_rng(8)
        data = rng.random((5, 3))

        def euclidean(a, b):
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

        result = memory_utils.chunked_pairwise_computation(data, euclidean, chunk_size=99)
        np.testing.assert_allclose(result, euclidean(data, data), atol=1e-12)

    def test_chunk_size_one_still_agrees(self):
        rng = np.random.default_rng(9)
        data = rng.random((6, 2))

        def euclidean(a, b):
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

        result = memory_utils.chunked_pairwise_computation(data, euclidean, chunk_size=1)
        np.testing.assert_allclose(result, euclidean(data, data), atol=1e-12)

    def test_memory_efficient_pairwise_similarity(self):
        rng = np.random.default_rng(10)
        data = rng.integers(0, 2, (10, 5)).astype(bool)

        def point_to_array(point, array):
            point = point.reshape(1, -1)
            inter = np.sum(point & array, axis=1)
            union = np.sum(point | array, axis=1)
            return np.divide(inter, union, out=np.ones(len(array)), where=union > 0)

        result = memory_utils.memory_efficient_pairwise_similarity(
            data=data, point_similarity_func=point_to_array,
            max_memory_gb=1.0, use_symmetry=True)
        assert result.shape == (10, 10)
        np.testing.assert_allclose(result, result.T, atol=1e-12)
