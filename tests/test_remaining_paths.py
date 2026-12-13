# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for the remaining kernel, memory, 1-D and file-loading branches.

What is left after the family and edge suites is mostly reached by an argument
combination the metrics never produce: a kernel named directly rather than via a
learned metric, a chunk size small enough to loop, a 1-D input where the metrics
pass 2-D, or a file rather than an array.
"""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.io import (
    load_distribution_data,
    prepare_distribution_data,
)
from distmeasures.utils import memory_utils
from distmeasures.utils.learned_utils import (
    cosine_kernel,
    linear_kernel,
    pairwise_kernels,
    polynomial_kernel,
    rbf_kernel,
    sigmoid_kernel,
)


@pytest.fixture
def features():
    return np.random.default_rng(31).normal(size=(6, 3))


class TestKernels:

    def test_linear_is_the_gram_matrix(self, features):
        np.testing.assert_allclose(linear_kernel(features, features),
                                   features @ features.T)

    def test_linear_is_symmetric(self, features):
        result = linear_kernel(features, features)
        np.testing.assert_allclose(result, result.T, atol=1e-12)

    @pytest.mark.parametrize("kernel", [polynomial_kernel, rbf_kernel,
                                        sigmoid_kernel, cosine_kernel])
    def test_shape_and_finiteness(self, kernel, features):
        result = kernel(features, features)
        assert result.shape == (6, 6)
        assert np.all(np.isfinite(result))

    def test_rbf_gamma_defaults_to_one_over_features(self, features):
        """gamma=None must derive a value rather than fail."""
        np.testing.assert_allclose(rbf_kernel(features, features),
                                   rbf_kernel(features, features,
                                              gamma=1.0 / features.shape[1]))

    def test_sigmoid_gamma_defaults(self, features):
        np.testing.assert_allclose(sigmoid_kernel(features, features),
                                   sigmoid_kernel(features, features,
                                                  gamma=1.0 / features.shape[1]))

    def test_rbf_diagonal_is_one(self, features):
        np.testing.assert_allclose(np.diag(rbf_kernel(features, features)), 1.0)

    def test_cosine_diagonal_is_one(self, features):
        np.testing.assert_allclose(np.diag(cosine_kernel(features, features)),
                                   1.0, atol=1e-12)

    def test_cosine_tolerates_a_zero_row(self):
        """A zero vector has no direction; the norm floor must prevent a
        division by zero rather than yielding NaN."""
        data = np.array([[0.0, 0.0], [1.0, 1.0]])
        assert np.all(np.isfinite(cosine_kernel(data, data)))

    @pytest.mark.parametrize("name", ["linear", "polynomial", "poly", "rbf",
                                      "sigmoid", "cosine"])
    def test_dispatch_by_name(self, name, features):
        assert pairwise_kernels(features, features, metric=name).shape == (6, 6)

    def test_dispatch_with_a_distinct_second_argument(self, features):
        other = features[:3]
        assert pairwise_kernels(features, other, metric="rbf").shape == (6, 3)

    def test_unknown_kernel_rejected(self, features):
        with pytest.raises(ValueError, match="Unknown kernel metric"):
            pairwise_kernels(features, features, metric="nonsense")


class TestMemoryUtilsBranches:

    def test_tiny_budget_still_yields_a_usable_chunk(self):
        assert memory_utils.calculate_optimal_chunk_size_advanced(100_000, 5_000, 1) >= 1

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 100])
    def test_every_chunk_size_agrees_with_the_direct_computation(self, chunk_size):
        rng = np.random.default_rng(12)
        data = rng.random((7, 3))

        def euclidean(a, b):
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

        result = memory_utils.chunked_pairwise_computation(data, euclidean,
                                                           chunk_size=chunk_size)
        np.testing.assert_allclose(result, euclidean(data, data), atol=1e-12)

    def test_large_grid_triggers_the_progress_branch(self):
        """Blocks above the internal threshold take a different path through
        the chunk loop."""
        rng = np.random.default_rng(13)
        data = rng.random((110, 2))

        def euclidean(a, b):
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

        result = memory_utils.chunked_pairwise_computation(data, euclidean,
                                                           chunk_size=105)
        assert result.shape == (110, 110)
        np.testing.assert_allclose(result, result.T, atol=1e-12)

    @pytest.mark.parametrize("budget", [1e-9, 1e-4, 1.0])
    def test_every_memory_budget_gives_the_same_matrix(self, budget):
        """The budget selects the strategy internally; the answer must not
        depend on which one it picks."""
        rng = np.random.default_rng(14)
        data = rng.random((9, 3))

        def euclidean(a, b):
            return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)

        result = memory_utils.adaptive_pairwise_computation(
            data=data, distance_func=euclidean, max_memory_gb=budget)
        np.testing.assert_allclose(result, euclidean(data, data), atol=1e-10)

    def test_memory_efficient_pairwise_fills_every_row(self):
        rng = np.random.default_rng(15)
        data = rng.random((8, 3))

        def point_to_array(point, array):
            return np.linalg.norm(array - point.reshape(1, -1), axis=1)

        result = memory_utils.memory_efficient_pairwise(
            data=data, point_distance_func=point_to_array,
            max_memory_gb=1.0, use_symmetry=False)
        assert result.shape == (8, 8)
        assert np.all(np.isfinite(result))


class TestOneDimensionalBinaryInputs:
    """The 1-D branch of array-to-array, which the suites reach only in 2-D."""

    @pytest.mark.parametrize("name", ["roger_tanimoto", "hamann", "russell_rao",
                                      "sokal_sneath_i", "hamming", "simple_matching"])
    def test_flat_vectors_agree_with_their_row_form(self, name):
        flat = np.array([1, 0, 1, 1, 0, 1])
        other = np.array([1, 1, 0, 1, 0, 0])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            direct = float(np.asarray(get_distance(name, flat, other), dtype=float))
            as_rows = np.asarray(get_distance(name, flat[None, :], other[None, :]),
                                 dtype=float)
        assert direct == pytest.approx(float(as_rows.ravel()[0]), nan_ok=True)

    @pytest.mark.parametrize("name", ["roger_tanimoto", "hamann", "russell_rao"])
    def test_degenerate_flat_vectors_do_not_raise(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            get_distance(name, np.zeros(4, dtype=int), np.ones(4, dtype=int))


class TestDistributionFileLoading:

    @pytest.fixture
    def counts_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "counts.csv"
            path.write_text("50,30,20\n40,40,20\n", encoding="utf-8")
            yield str(path)

    @pytest.fixture
    def single_row_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "one.csv"
            path.write_text("50,30,20\n", encoding="utf-8")
            yield str(path)

    def test_loads_without_normalizing(self, counts_file):
        data = load_distribution_data(counts_file, normalize=False)
        assert data.shape == (2, 3)
        assert data.sum() == pytest.approx(200.0)

    def test_normalizes_rows(self, counts_file):
        data = load_distribution_data(counts_file, normalize=True)
        np.testing.assert_allclose(data.sum(axis=1), 1.0)

    def test_normalizes_a_single_row_file(self, single_row_file):
        data = load_distribution_data(single_row_file, normalize=True)
        assert data.ndim == 1
        assert data.sum() == pytest.approx(1.0)

    def test_smoothing_removes_zeros(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "z.csv"
            path.write_text("100,0,0\n", encoding="utf-8")
            data = load_distribution_data(str(path), normalize=True, epsilon=1e-9)
        assert (data > 0).all()

    def test_prepare_from_files(self, counts_file):
        x, y = prepare_distribution_data(counts_file, counts_file,
                                         normalize=True, validate=True)
        np.testing.assert_allclose(x.sum(axis=1), 1.0)
        np.testing.assert_allclose(y.sum(axis=1), 1.0)

    def test_prepare_normalizes_a_two_dimensional_list(self):
        x, _ = prepare_distribution_data([[1, 1], [2, 6]], normalize=True)
        np.testing.assert_allclose(x.sum(axis=1), 1.0)

    def test_prepare_leaves_y_none(self):
        _, y = prepare_distribution_data([0.5, 0.5])
        assert y is None

    @pytest.mark.parametrize("bad", [42, object()])
    def test_prepare_rejects_unsupported_types(self, bad):
        with pytest.raises(TypeError, match="x must be"):
            prepare_distribution_data(bad)

    def test_prepare_rejects_unsupported_y(self):
        with pytest.raises(TypeError, match="y must be"):
            prepare_distribution_data([0.5, 0.5], 42)
