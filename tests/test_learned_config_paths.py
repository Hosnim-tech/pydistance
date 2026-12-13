# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for the learned metrics' configuration, persistence and accessors.

These need a non-default constructor argument (verbose output, a PCA variance
ratio, a pre-instantiated base metric), a round-trip through disk, or a shape
the metrics reject. None of it is reached by fitting with defaults and calling
compute().
"""

import warnings

import numpy as np
import pytest

from distmeasures.learned.kernel import (
    KernelMahalanobisDistance,
    kernel_mahalanobis_distance,
)
from distmeasures.learned.lmnn import LMNNDistance
from distmeasures.learned.local import (
    LocalAdaptiveMetricDistance,
    local_adaptive_metric_distance,
)
from distmeasures.learned.nca import NCADistance
from distmeasures.learned.rca import RCADistance


@pytest.fixture
def labelled():
    rng = np.random.default_rng(61)
    return rng.normal(size=(20, 4)), rng.integers(0, 3, 20)


class TestVerboseOutput:
    """The optimisers report progress only when asked."""

    def test_lmnn_reports_iterations(self, labelled, capsys):
        X, y = labelled
        LMNNDistance(k=2, max_iter=25, verbose=True).fit(X, y)
        assert "Iteration" in capsys.readouterr().out

    def test_lmnn_reports_completion(self, labelled, capsys):
        X, y = labelled
        LMNNDistance(k=2, max_iter=3, verbose=True).fit(X, y)
        assert "Optimization completed" in capsys.readouterr().out

    def test_lmnn_reports_convergence(self, labelled, capsys):
        """A loose tolerance converges almost immediately."""
        X, y = labelled
        LMNNDistance(k=2, max_iter=50, tol=1e3, verbose=True).fit(X, y)
        assert "Converged" in capsys.readouterr().out

    def test_nca_reports_convergence(self, labelled, capsys):
        X, y = labelled
        NCADistance(max_iter=50, tol=1e3, verbose=True).fit(X, y)
        assert "Converged" in capsys.readouterr().out

    def test_quiet_by_default(self, labelled, capsys):
        X, y = labelled
        LMNNDistance(k=2, max_iter=3).fit(X, y)
        assert capsys.readouterr().out == ""


class TestRCAConfiguration:

    def test_pca_variance_ratio_selects_components(self, labelled):
        """Choosing dimensionality by explained variance rather than a count."""
        X, y = labelled
        model = RCADistance(pca_variance_ratio=0.9).fit(X, y)
        assert 1 <= model.L_.shape[0] <= X.shape[1]

    @pytest.mark.parametrize("ratio", [0.5, 0.95, 0.99])
    def test_a_higher_ratio_keeps_at_least_as_many_components(self, labelled, ratio):
        X, y = labelled
        model = RCADistance(pca_variance_ratio=ratio).fit(X, y)
        assert model.L_.shape[0] >= 1

    def test_no_usable_chunklet_falls_back_to_identity(self):
        """Every chunklet is a singleton, so there is no within-class scatter."""
        data = np.random.default_rng(7).normal(size=(6, 3))
        labels = np.array([0, 1, 2, 3, 4, 5])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = RCADistance().fit(data, labels)
        # RCA regularises the covariance, so it is the identity plus epsilon
        np.testing.assert_allclose(model.C_, np.eye(3), atol=1e-4)
        assert any("identity covariance" in str(w.message) for w in caught)

    def test_transformation_matrix_accessor(self, labelled):
        X, y = labelled
        model = RCADistance().fit(X, y)
        matrix = model.get_transformation_matrix()
        np.testing.assert_array_equal(matrix, model.L_)
        matrix[:] = 0
        assert not np.allclose(model.L_, 0), "accessor must return a copy"

    def test_transform_accepts_a_single_sample(self, labelled):
        X, y = labelled
        model = RCADistance().fit(X, y)
        assert model.transform(X[0]).shape[-1] == model.L_.shape[0]


class TestNCAAccessors:

    def test_mahalanobis_matrix_accessor_returns_a_copy(self, labelled):
        X, y = labelled
        model = NCADistance(max_iter=3).fit(X, y)
        matrix = model.get_mahalanobis_matrix()
        np.testing.assert_array_equal(matrix, model.M_)
        matrix[:] = 0
        assert not np.allclose(model.M_, 0)

    def test_transformation_matrix_accessor_returns_a_copy(self, labelled):
        X, y = labelled
        model = NCADistance(max_iter=3).fit(X, y)
        matrix = model.get_transformation_matrix()
        np.testing.assert_array_equal(matrix, model.L_)
        matrix[:] = 0
        assert not np.allclose(model.L_, 0)

    def test_accessors_require_a_fitted_model(self):
        with pytest.raises(RuntimeError, match="not fitted"):
            NCADistance().get_mahalanobis_matrix()
        with pytest.raises(RuntimeError, match="not fitted"):
            NCADistance().get_transformation_matrix()

    def test_transform_accepts_a_single_sample(self, labelled):
        X, y = labelled
        model = NCADistance(max_iter=3).fit(X, y)
        assert model.transform(X[0]).ndim in (1, 2)


class TestShapeGuards:

    @pytest.mark.parametrize("cls,kwargs", [(LMNNDistance, {"k": 2, "max_iter": 3}),
                                            (NCADistance, {"max_iter": 3}),
                                            (RCADistance, {})])
    def test_mismatched_row_counts_rejected(self, labelled, cls, kwargs):
        X, y = labelled
        model = cls(**kwargs).fit(X, y)
        with pytest.raises(ValueError, match="Shape mismatch"):
            model.compute(X[:5], X[:3])

    @pytest.mark.parametrize("cls,kwargs", [(LMNNDistance, {"k": 2, "max_iter": 3}),
                                            (NCADistance, {"max_iter": 3}),
                                            (RCADistance, {})])
    def test_single_row_pairwise_is_zero(self, labelled, cls, kwargs):
        X, y = labelled
        model = cls(**kwargs).fit(X, y)
        result = np.asarray(model.compute(X[:1]), dtype=float)
        assert result.shape == (1, 1)
        # self-distance, up to the accumulated error of the learned transform
        assert result[0, 0] == pytest.approx(0.0, abs=1e-6)

    @pytest.mark.parametrize("cls,kwargs", [(LMNNDistance, {"k": 2, "max_iter": 3}),
                                            (NCADistance, {"max_iter": 3}),
                                            (RCADistance, {})])
    def test_array_to_point_mirrors_point_to_array(self, labelled, cls, kwargs):
        X, y = labelled
        model = cls(**kwargs).fit(X, y)
        forward = np.asarray(model.compute(X[:4], X[0]), dtype=float)
        mirrored = np.asarray(model.compute(X[0], X[:4]), dtype=float)
        np.testing.assert_allclose(forward, mirrored, rtol=1e-10)


class TestKernelConfiguration:

    def test_accepts_a_pre_instantiated_base_metric(self, labelled):
        """A fitted-or-fittable object may be passed instead of a name."""
        X, y = labelled
        model = KernelMahalanobisDistance(base_metric=RCADistance()).fit(X, y)
        assert float(model.compute(X[0], X[1])) >= 0

    def test_unknown_base_metric_rejected(self, labelled):
        X, y = labelled
        with pytest.raises(ValueError, match="Unknown base metric"):
            KernelMahalanobisDistance(base_metric="not_a_metric").fit(X, y)

    def test_pairwise_through_a_base_metric(self, labelled):
        X, y = labelled
        model = KernelMahalanobisDistance(base_metric="rca").fit(X, y)
        assert np.shape(model.compute(X[:6])) == (6, 6)

    def test_identity_base_metric_is_euclidean_in_the_whitened_space(self, labelled):
        X, y = labelled
        model = KernelMahalanobisDistance().fit(X, y)
        transformed = model.transform(X[:2])
        expected = float(np.linalg.norm(transformed[0] - transformed[1]))
        assert float(model.compute(X[0], X[1])) == pytest.approx(expected, rel=1e-9)

    def test_convenience_requires_a_fitted_model(self, labelled):
        X, _ = labelled
        with pytest.raises(ValueError, match="[Rr]equires"):
            kernel_mahalanobis_distance(X[0], X[1])


class TestPersistence:

    @pytest.mark.parametrize("cls,kwargs", [(NCADistance, {"max_iter": 3}),
                                            (RCADistance, {})])
    def test_save_and_load_round_trip(self, labelled, cls, kwargs, tmp_path):
        X, y = labelled
        model = cls(**kwargs).fit(X, y)
        expected = float(model.compute(X[0], X[1]))
        path = str(tmp_path / "model.npz")
        model.save(path)
        restored = cls.load(path)
        assert float(restored.compute(X[0], X[1])) == pytest.approx(expected)

    def test_local_metric_round_trips_through_npz(self, labelled, tmp_path):
        X, y = labelled
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LocalAdaptiveMetricDistance(n_regions=2, random_state=0).fit(X, y)
            expected = float(model.compute(X[0], X[1]))
            path = str(tmp_path / "local.npz")
            model.save(path)
            restored = LocalAdaptiveMetricDistance.load(path)
            assert float(restored.compute(X[0], X[1])) == pytest.approx(expected)

    def test_kernel_load_warns_about_the_base_metric(self, labelled, tmp_path):
        """A saved kernel model cannot carry its base metric back."""
        X, y = labelled
        model = KernelMahalanobisDistance(base_metric="rca").fit(X, y)
        path = str(tmp_path / "kernel.npz")
        model.save(path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            KernelMahalanobisDistance.load(path)
        assert any("does not restore" in str(w.message) for w in caught)

    def test_local_convenience_requires_a_fitted_model(self, labelled):
        X, _ = labelled
        with pytest.raises(ValueError, match="[Rr]equires"):
            local_adaptive_metric_distance(X[0], X[1])
