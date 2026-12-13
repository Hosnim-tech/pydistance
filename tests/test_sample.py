# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The sample measures: Wasserstein, energy distance and MMD.

Checked against scipy (wasserstein_distance, wasserstein_distance_nd and
energy_distance), against their definitions written out with explicit
loops, and against properties that hold by construction: a shift of a
sample moves the 1-Wasserstein distance by exactly the shift, and the
linear-kernel MMD is the distance between the means.
"""

import itertools
import math

import numpy as np
import pytest
import scipy.stats as st

from distmeasures import get_distance
from distmeasures.cross import cross_distance, nearest
from distmeasures.sample import (
    EnergyDistance,
    MMDDistance,
    energy_distance,
    mmd_distance,
    wasserstein_distance,
)

_rng = np.random.default_rng(2009)
ONE = [(_rng.normal(0, 1, n), _rng.normal(1, 2, m)) for n, m in [(1, 1), (5, 5), (8, 13), (30, 17)]]
SEVERAL = [(_rng.normal(size=(n, d)), _rng.normal(0.5, 1, size=(m, d)))
           for n, m, d in [(4, 4, 2), (6, 9, 2), (10, 7, 3), (12, 12, 5)]]


class TestWasserstein:

    @pytest.mark.parametrize("x, y", ONE)
    def test_one_variable_against_scipy(self, x, y):
        assert wasserstein_distance(x, y) == pytest.approx(st.wasserstein_distance(x, y),
                                                           rel=1e-12)

    @pytest.mark.parametrize("x, y", SEVERAL)
    def test_several_variables_against_scipy(self, x, y):
        assert wasserstein_distance(x, y) == pytest.approx(st.wasserstein_distance_nd(x, y),
                                                           rel=1e-7)

    def test_order_p_in_one_variable_equals_the_transport_problem(self):
        """The closed form and the linear program agree, for p = 1, 2, 3."""
        from distmeasures.sample.wasserstein import _one_variable, _transport
        for (x, y), p in itertools.product(ONE[1:], [1, 2, 3]):
            assert _one_variable(x, y, p) == pytest.approx(
                _transport(x[:, None], y[:, None], p), rel=1e-7)

    def test_equal_sizes_are_an_assignment(self):
        """With n = m and uniform weights, an optimal plan is a permutation."""
        x, y = SEVERAL[0]
        best = min(np.mean(np.linalg.norm(x - y[list(perm)], axis=1) ** 2)
                   for perm in itertools.permutations(range(len(y))))
        assert wasserstein_distance(x, y, p=2) == pytest.approx(math.sqrt(best), rel=1e-12)

    def test_a_shift_moves_it_by_the_shift(self):
        x = ONE[3][0]
        assert wasserstein_distance(x, x + 2.5) == pytest.approx(2.5, rel=1e-12)
        assert wasserstein_distance(x, x[::-1]) == 0.0

    def test_samples_that_do_not_overlap(self):
        assert wasserstein_distance([0, 1, 3], [5, 6, 8]) == 5.0

    @pytest.mark.parametrize("p", [0.5, -1, np.inf, "a"])
    def test_p_is_at_least_one(self, p):
        with pytest.raises(ValueError, match="p must"):
            wasserstein_distance([0, 1], [1, 2], p=p)


class TestEnergy:

    @pytest.mark.parametrize("x, y", ONE)
    def test_one_variable_against_scipy(self, x, y):
        assert energy_distance(x, y) == pytest.approx(st.energy_distance(x, y), rel=1e-12)

    @pytest.mark.parametrize("x, y", SEVERAL)
    def test_against_the_definition(self, x, y):
        def mean_distance(a, b):
            return np.mean([np.linalg.norm(u - v) for u in a for v in b])

        expected = math.sqrt(2 * mean_distance(x, y) - mean_distance(x, x) - mean_distance(y, y))
        assert energy_distance(x, y) == pytest.approx(expected, rel=1e-12)

    def test_by_hand(self):
        assert energy_distance([0], [2]) == 2.0
        assert energy_distance([0, 1], [1, 0]) == 0.0


class TestMMD:

    @pytest.mark.parametrize("x, y", SEVERAL)
    def test_rbf_against_the_definition(self, x, y):
        gamma = 1.0 / x.shape[1]

        def k(a, b):
            return np.mean([math.exp(-gamma * np.sum((u - v) ** 2)) for u in a for v in b])

        expected = math.sqrt(k(x, x) + k(y, y) - 2 * k(x, y))
        assert mmd_distance(x, y) == pytest.approx(expected, rel=1e-10)

    @pytest.mark.parametrize("x, y", SEVERAL)
    def test_the_linear_kernel_compares_the_means(self, x, y):
        assert mmd_distance(x, y, kernel="linear") == pytest.approx(
            np.linalg.norm(x.mean(axis=0) - y.mean(axis=0)), rel=1e-10)

    def test_kernels_and_options(self):
        x, y = SEVERAL[1]
        values = {k: mmd_distance(x, y, kernel=k) for k in ("rbf", "laplacian", "polynomial")}
        assert all(v > 0 for v in values.values())
        assert mmd_distance(x, y, gamma=0.1) != values["rbf"]
        assert mmd_distance(x, y, kernel="polynomial", degree=2, coef0=0.0) != values["polynomial"]

    def test_a_kernel_function(self):
        x, y = SEVERAL[2]

        def linear(a, b):
            return a @ b.T

        assert mmd_distance(x, y, kernel=linear) == pytest.approx(
            mmd_distance(x, y, kernel="linear"), rel=1e-12)

    @pytest.mark.parametrize("kernel", ["gaussian", "cosine", 3])
    def test_unknown_kernels(self, kernel):
        with pytest.raises(ValueError, match="kernel must be one of rbf, laplacian"):
            mmd_distance([0], [1], kernel=kernel)

    @pytest.mark.parametrize("gamma", [0, -1, np.nan])
    def test_gamma(self, gamma):
        with pytest.raises(ValueError, match="gamma must be a positive number or None"):
            mmd_distance([0], [1], gamma=gamma)


class TestCollections:

    @pytest.mark.parametrize("name, kwargs", [("energy", {}), ("mmd", {}),
                                              ("mmd", {"kernel": "laplacian", "gamma": 0.3})])
    def test_cached_terms_give_the_single_comparison(self, name, kwargs):
        samples = [x for x, _ in ONE] + [y for _, y in ONE]
        pairwise = get_distance(name, samples, **kwargs)
        cross = cross_distance(name, samples[:3], samples, **kwargs)
        for i, j in itertools.product(range(len(samples)), repeat=2):
            single = get_distance(name, samples[i], samples[j], **kwargs)
            assert pairwise[i, j] == single
            if i < 3:
                assert cross[i, j] == single

    def test_cross_in_worker_processes(self):
        samples = [x for x, _ in ONE]
        np.testing.assert_array_equal(cross_distance("energy", samples, samples[::-1], n_jobs=2),
                                      cross_distance("energy", samples, samples[::-1]))

    def test_unusable_items_in_a_matrix(self):
        samples = [[0.0, 1.0], [0.0, np.nan], [[1.0, 2.0]], [1.0, 2.0, 3.0]]
        with pytest.raises(ValueError, match="same number of variables"):
            get_distance("energy", samples)
        result = get_distance("energy", [[0.0, 1.0], [0.0, np.nan], [2.0]])
        assert np.isnan(result[1]).all() and np.isnan(result[:, 1]).all()
        assert result[0, 2] == energy_distance([0.0, 1.0], [2.0])

    def test_nearest_sample(self):
        reference = [np.zeros(5), np.full(5, 3.0), np.full(5, -1.0)]
        idx, _ = nearest("wasserstein", [2.5, 3.5, 3.0], reference, k=1)
        assert idx.tolist() == [1]

    def test_the_cross_options_are_checked(self):
        with pytest.raises(ValueError, match="kernel must be"):
            cross_distance("mmd", [[0.0]], [[1.0]], kernel="nope")
        assert MMDDistance()._params(kernel="rbf", unused=1)["kernel"] == "rbf"
        assert EnergyDistance()._params() == {}

    def test_a_string_is_not_a_sample(self):
        with pytest.raises(TypeError, match="numeric sample"):
            energy_distance("abc", [1, 2])
