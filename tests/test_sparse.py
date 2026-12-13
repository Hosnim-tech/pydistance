# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""scipy sparse input for the binary measures, cosine, angular distance and the
inner product.

Each is compared on sparse input with its dense result, in every mode and for
every sparse format, including the cases with their own rules: a pair of
all-zero rows, a zero vector, rows too small or too large to square. The
binary measures are evaluated on whole-number counts, so they must agree
exactly; the angular ones agree to rounding.
"""

import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from distmeasures import get_distance
from distmeasures.cross import cross_distance, nearest, pairwise_distance
from distmeasures.metadata import find_metrics
from distmeasures.registry import DISTANCE_REGISTRY, _load_distance_class
from distmeasures.utils.sparse import (
    as_rows,
    dense,
    paired_sums,
    row_max_abs,
    rows_all_finite,
    sparse_modes,
)

BINARY = find_metrics(family="binary")
ANGULAR = ["cosine", "angular_distance", "inner_product"]
FORMATS = {"csr_matrix": sp.csr_matrix, "csr_array": sp.csr_array,
           "csc_matrix": sp.csc_matrix, "coo_array": sp.coo_array, "lil_matrix": sp.lil_matrix}

_rng = np.random.default_rng(3)
BITS_X = _rng.integers(0, 2, (12, 9))
BITS_Y = _rng.integers(0, 2, (7, 9))
BITS_X[0] = 0
BITS_Y[1] = 0
BITS_X[2] = 1

REALS_X = _rng.normal(size=(15, 30)) * (_rng.random((15, 30)) < 0.3)
REALS_Y = _rng.normal(size=(9, 30)) * (_rng.random((9, 30)) < 0.3)
REALS_X[0] = 0
REALS_Y[2] = 0
REALS_X[3] = 2 * REALS_X[4]
REALS_X[5] = -REALS_X[6]
REALS_X[7] *= 1e-200
REALS_X[8] *= 1e200
REALS_Y[3, 0] = np.inf
REALS_Y[4, 1] = np.nan


def _data(name):
    if name in BINARY:
        return BITS_X, BITS_Y
    if name == "inner_product":
        # Finite rows of ordinary size: the inner product of the others overflows.
        return REALS_X[:7], REALS_Y[:3]
    return REALS_X, REALS_Y


def _same(name, actual, expected):
    actual, expected = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert actual.shape == expected.shape
    if name in BINARY:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14, equal_nan=True)


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def test_the_measures_that_accept_sparse_input():
    accepting = sorted(name for name in DISTANCE_REGISTRY
                       if getattr(_load_distance_class(name), "accepts_sparse", False))
    assert accepting == sorted(BINARY + ANGULAR)
    assert len(BINARY) == 19


@pytest.mark.parametrize("name", BINARY + ANGULAR)
class TestEveryMode:

    @pytest.mark.parametrize("fmt", FORMATS.values(), ids=FORMATS.keys())
    def test_pairwise(self, name, fmt):
        X, _ = _data(name)
        _same(name, _quiet(get_distance, name, fmt(X)), _quiet(get_distance, name, X))

    def test_point_to_point(self, name):
        X, Y = _data(name)
        expected = _quiet(get_distance, name, X[3], Y[1])
        assert isinstance(_quiet(get_distance, name, sp.coo_array(X[3]), sp.coo_array(Y[1])), float)
        _same(name, _quiet(get_distance, name, sp.coo_array(X[3]), sp.coo_array(Y[1])), expected)
        _same(name, _quiet(get_distance, name, sp.coo_array(X[3]), Y[1]), expected)
        # A one-row matrix is a set of one item, as it is when dense.
        _same(name, _quiet(get_distance, name, list(X[3]), sp.csr_matrix(Y[1:2])),
              _quiet(get_distance, name, X[3], Y[1:2]))

    def test_point_to_array_and_array_to_point(self, name):
        X, Y = _data(name)
        _same(name, _quiet(get_distance, name, sp.coo_array(X[3]), sp.csr_matrix(Y)),
              _quiet(get_distance, name, X[3], Y))
        _same(name, _quiet(get_distance, name, sp.csr_matrix(Y), sp.coo_array(X[3])),
              _quiet(get_distance, name, Y, X[3]))

    def test_array_to_array(self, name):
        X, Y = _data(name)
        X = X[:len(Y)]
        expected = _quiet(get_distance, name, X, Y)
        _same(name, _quiet(get_distance, name, sp.csr_matrix(X), sp.csr_array(Y)), expected)
        _same(name, _quiet(get_distance, name, X, sp.csr_array(Y)), expected)
        _same(name, _quiet(get_distance, name, sp.csc_matrix(X), Y), expected)

    def test_axis_one(self, name):
        X, Y = _data(name)
        X = X[:len(Y)]
        _same(name, _quiet(get_distance, name, sp.csc_matrix(X.T), sp.csr_matrix(Y.T), axis=1),
              _quiet(get_distance, name, X, Y))
        _same(name, _quiet(get_distance, name, sp.csc_matrix(X.T), axis=1),
              _quiet(get_distance, name, X))

    def test_cross_and_nearest(self, name):
        X, Y = _data(name)
        expected = np.array([_quiet(get_distance, name, x, Y) for x in X])
        _same(name, _quiet(cross_distance, name, sp.coo_array(X[1]), sp.csr_array(Y)),
              expected[1:2])
        _same(name, _quiet(cross_distance, name, sp.csr_matrix(X), sp.csr_array(Y)), expected)
        _same(name, _quiet(cross_distance, name, sp.csr_matrix(X), Y), expected)
        _same(name, _quiet(cross_distance, name, sp.csc_matrix(X.T), sp.csc_matrix(Y.T), axis=1),
              expected)
        _same(name, _quiet(pairwise_distance, name, sp.csr_matrix(X), n_jobs=2),
              _quiet(get_distance, name, X))
        _same(name, _quiet(nearest, name, sp.csr_matrix(X[4]), sp.csr_matrix(Y), k=3)[1],
              _quiet(nearest, name, X[4], Y, k=3)[1])
        _same(name, _quiet(nearest, name, sp.csr_matrix(X[:3]), Y, k=2, batch=True)[1],
              _quiet(nearest, name, X[:3], Y, k=2, batch=True)[1])


class TestRules:

    def test_binary_values_are_checked(self):
        with pytest.raises(ValueError, match="only 0 and 1"):
            get_distance("jaccard", sp.csr_matrix([[0, 2, 1]]), sp.csr_matrix([[0, 1, 1]]))
        with pytest.raises(ValueError, match="only 0 and 1"):
            get_distance("hamming", sp.csr_matrix([[0, 2, 1]]))

    def test_the_numbers_of_features_must_match(self):
        with pytest.raises(ValueError, match="same number of features"):
            get_distance("cosine", sp.csr_matrix(np.ones((2, 3))), sp.csr_matrix(np.ones((2, 4))))

    def test_paired_rows_need_the_same_shape(self):
        with pytest.raises(ValueError, match="same shape"):
            get_distance("jaccard", sp.csr_matrix(np.ones((2, 3))), sp.csr_matrix(np.ones((3, 3))))

    def test_empty_input_gives_nan_with_a_warning(self):
        with pytest.warns(UserWarning, match="empty"):
            assert np.isnan(get_distance("cosine", sp.csr_matrix((0, 3))))

    def test_the_axis_is_checked(self):
        with pytest.raises(ValueError):
            get_distance("cosine", sp.csr_matrix(np.ones((2, 3))), axis=2)

    def test_measures_without_sparse_support_still_refuse_it(self):
        with pytest.raises(TypeError, match=r"toarray\(\)"):
            cross_distance("euclidean", sp.csr_matrix(np.ones((2, 3))), np.ones((2, 3)))

    def test_a_large_sparse_matrix_is_never_made_dense(self, monkeypatch):
        """Documents as sets of 50,000 possible words: the pairwise Jaccard
        matrix is computed without a dense copy of the data."""
        rng = np.random.default_rng(8)
        X = sp.random(40, 50_000, density=0.001, format="csr", random_state=rng)
        X.data[:] = 1.0

        def no_dense(*args, **kwargs):
            raise AssertionError("made dense")

        monkeypatch.setattr(sp.csr_matrix, "toarray", no_dense)
        monkeypatch.setattr(sp.csr_matrix, "todense", no_dense)
        result = _quiet(get_distance, "jaccard", X)
        assert result.shape == (40, 40)
        assert np.all(np.diag(result) == 1.0)


class TestHelpers:

    def test_as_rows(self):
        assert as_rows(sp.coo_array(np.array([1, 0, 2]))).shape == (1, 3)
        assert isinstance(as_rows([[1, 2]]), np.ndarray)

    def test_dense(self):
        np.testing.assert_array_equal(dense(sp.csr_matrix([[1, 0]])), [[1.0, 0.0]])
        np.testing.assert_array_equal(dense([[1, 0]]), [[1.0, 0.0]])

    def test_paired_sums(self):
        x, y = np.array([[1.0, 2.0], [3.0, 0.0]]), np.array([[4.0, 1.0], [1.0, 5.0]])
        for a, b in [(x, y), (sp.csr_array(x), y), (x, sp.csr_array(y)),
                     (sp.csr_array(x), sp.csr_array(y))]:
            np.testing.assert_array_equal(paired_sums(a, b), [6.0, 3.0])

    def test_row_statistics(self):
        x = np.array([[0.0, -3.0], [np.inf, 1.0], [0.0, 0.0]])
        for v in (x, sp.csr_array(x)):
            np.testing.assert_array_equal(row_max_abs(v), [3.0, np.inf, 0.0])
            np.testing.assert_array_equal(rows_all_finite(v), [True, False, True])
        np.testing.assert_array_equal(row_max_abs(np.empty((2, 0))), [0.0, 0.0])
        np.testing.assert_array_equal(row_max_abs(sp.csr_array((2, 0))), [0.0, 0.0])

    def test_sparse_modes_with_a_plain_formula(self):
        def cross(x, y):
            return dense(x @ y.T)

        def rowwise(x, y):
            return paired_sums(x, y)

        x = sp.csr_array(np.array([[1.0, 2.0], [0.0, 1.0]]))
        np.testing.assert_array_equal(sparse_modes(x, None, 0, cross, rowwise), [[5, 2], [2, 1]])
        np.testing.assert_array_equal(sparse_modes(x, x, 0, cross, rowwise), [5, 1])
