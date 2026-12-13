# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""cross_distance, pairwise_distance, nearest and dataset_statistics.

A cross matrix is every item of X against every item of Y, so each of its rows
must be what get_distance gives for that item against Y. That is checked for
every registered measure, through whichever path computes it: a compiled
kernel (scipy's cdist, a matrix product of contingency counts or of unit
rows), point-to-array calls, or point-to-point calls for sequences.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.base import BaseDistance
from distmeasures.cross import (
    _result_dtype,
    cross_distance,
    dataset_statistics,
    nearest,
    pairwise_distance,
)
from distmeasures.metadata import get_metric_info
from distmeasures.registry import _load_distance_class
from test_mode_agreement import (  # noqa: F401  (fitted is a fixture)
    ARRAY_METRICS,
    LEARNED,
    MIXED_TYPES,
    NUMERIC,
    SEQUENCE_METRICS,
    _close,
    _data,
    _kwargs,
    fitted,
)

STATISTICAL = [name for name in ARRAY_METRICS if get_metric_info(name).statistics]
# What the estimate needs besides the data: the kind of each mixed feature.
OPTIONS = {"gower": {"feature_types": MIXED_TYPES}, "heom": {"feature_types": MIXED_TYPES}}


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def test_the_statistical_measures_are_the_twelve_expected():
    assert sorted(STATISTICAL) == sorted([
        "eskin", "iof", "of", "smirnov", "goodall", "gambaryan", "lin",
        "lin_normalized", "seuclidean", "mahalanobis", "gower", "heom"])


@pytest.mark.parametrize("name", ARRAY_METRICS)
class TestArrayMeasures:

    def test_each_row_is_a_point_to_array_call(self, name):
        X = _data(name)
        Y = X[1:4][::-1]
        kwargs = _kwargs(name)
        result = _quiet(cross_distance, name, X, Y, **kwargs)
        assert result.shape == (len(X), len(Y))
        assert result.dtype == np.float64
        _close(result, [_quiet(get_distance, name, x, Y, **kwargs) for x in X])

    def test_a_set_against_itself_is_the_pairwise_matrix(self, name):
        X = _data(name)
        kwargs = _kwargs(name)
        expected = _quiet(get_distance, name, X, **kwargs)
        np.testing.assert_array_equal(_quiet(cross_distance, name, X, X, **kwargs), expected)
        np.testing.assert_array_equal(_quiet(cross_distance, name, X, **kwargs), expected)

    def test_parallel_workers_give_the_serial_matrix(self, name):
        X = _data(name)
        Y = X[::-1]
        kwargs = _kwargs(name)
        _close(_quiet(cross_distance, name, X, Y, n_jobs=2, **kwargs),
               _quiet(cross_distance, name, X, Y, **kwargs))
        _close(_quiet(pairwise_distance, name, X, n_jobs=2, **kwargs),
               _quiet(get_distance, name, X, **kwargs))

    def test_axis_one_compares_columns(self, name):
        X = _data(name)
        Y = X[1:4]
        kwargs = _kwargs(name)
        np.testing.assert_array_equal(_quiet(cross_distance, name, X.T, Y.T, axis=1, **kwargs),
                                      _quiet(cross_distance, name, X, Y, **kwargs))


@pytest.mark.parametrize("name", SEQUENCE_METRICS)
def test_sequence_measures_compare_every_pair(name):
    items = _data(name)
    A, B = items[:4], items[2:]
    result = _quiet(cross_distance, name, A, B)
    assert result.shape == (len(A), len(B))
    _close(result, [[_quiet(get_distance, name, a, b) for b in B] for a in A])
    np.testing.assert_array_equal(_quiet(cross_distance, name, items, items),
                                  _quiet(get_distance, name, items))


def test_sequence_measures_run_in_worker_processes():
    words = ["kitten", "sitting", "mitten", "bitten", "fitting"]
    serial = cross_distance("edit_distance", words, words[::-1])
    np.testing.assert_array_equal(cross_distance("edit_distance", words, words[::-1], n_jobs=2),
                                  serial)
    np.testing.assert_array_equal(pairwise_distance("edit_distance", words, n_jobs=2),
                                  get_distance("edit_distance", words))


@pytest.mark.parametrize("name", LEARNED)
def test_a_fitted_learned_metric_is_used_as_given(fitted, name):
    models, X = fitted
    model = models[name]
    A, B = X[:5], X[5:9]
    result = _quiet(cross_distance, model, A, B)
    _close(result, [_quiet(model.compute, a, B) for a in A])
    idx, values = _quiet(nearest, model, A[0], B, k=2)
    _close(values, np.sort(result[0])[:2])


class TestDatasetStatistics:

    @pytest.mark.parametrize("name", STATISTICAL)
    def test_estimated_once_from_both_sets(self, name):
        X, options = _data(name), OPTIONS.get(name, {})
        A, B = X[:3], X[3:]
        stats = dataset_statistics(name, A, B, **options)
        assert set(stats) == set(get_metric_info(name).statistics)
        expected = [_quiet(get_distance, name, a, B, **stats, **options) for a in A]
        _close(_quiet(cross_distance, name, A, B, **options), expected)
        _close(_quiet(cross_distance, name, A, B, **stats, **options), expected)

    @pytest.mark.parametrize("name", STATISTICAL)
    def test_from_a_training_set(self, name):
        X, options = _data(name), OPTIONS.get(name, {})
        train, test = X[:4], X[4:]
        stats = _quiet(dataset_statistics, name, train, **options)
        _close(_quiet(cross_distance, name, test, train, **stats, **options),
               [_quiet(get_distance, name, t, train, **stats, **options) for t in test])

    @pytest.mark.parametrize("name", STATISTICAL)
    def test_the_pairwise_estimate_is_the_one_from_the_set_itself(self, name):
        X, options = _data(name), OPTIONS.get(name, {})
        _close(_quiet(get_distance, name, X, **dataset_statistics(name, X, **options), **options),
               _quiet(get_distance, name, X, **options))
        _close(_quiet(pairwise_distance, name, X, n_jobs=2, **options),
               _quiet(get_distance, name, X, **options))

    def test_options_of_the_estimate_reach_it(self):
        assert np.allclose(dataset_statistics("seuclidean", NUMERIC)["V"], NUMERIC.var(axis=0))
        assert np.allclose(dataset_statistics("seuclidean", NUMERIC, ddof=1)["V"],
                           NUMERIC.var(axis=0, ddof=1))
        A, B = NUMERIC[:2], NUMERIC[2:]
        V = np.vstack([A, B]).var(axis=0, ddof=1)
        _close(cross_distance("seuclidean", A, B, ddof=1),
               [get_distance("seuclidean", a, B, V=V) for a in A])

    def test_given_statistics_are_used_as_given(self):
        X = _data("eskin")
        m_k = np.full(X.shape[1], 7)
        _close(cross_distance("eskin", X[:2], X[2:], m_k=m_k),
               [get_distance("eskin", x, X[2:], m_k=m_k) for x in X[:2]])

    def test_a_measure_without_statistics_has_none(self):
        assert dataset_statistics("euclidean", NUMERIC) == {}
        assert dataset_statistics("edit_distance", ["a", "b"]) == {}


class TestCompiledKernels:
    """The numeric kernels are scipy's cdist, which does not see what this package does
    for non-finite values; those rows and columns are recomputed the ordinary way."""

    @pytest.mark.parametrize("name", ["euclidean", "manhattan", "chebyshev",
                                      "squared_euclidean", "minkowski"])
    def test_non_finite_values(self, name):
        X = NUMERIC.copy()
        Y = NUMERIC[::-1].copy()
        X[1, 2], X[3, 0], Y[0, 1], Y[4, 3] = np.inf, np.nan, -np.inf, np.nan
        _close(_quiet(cross_distance, name, X, Y),
               [_quiet(get_distance, name, x, Y) for x in X])

    def test_minkowski_takes_p_per_call(self):
        X, Y = NUMERIC[:3], NUMERIC[3:]
        for p in (1, 1.5, 3):
            _close(cross_distance("minkowski", X, Y, p=p),
                   [get_distance("minkowski", x, Y, p=p) for x in X])
        _close(cross_distance("minkowski", X, Y), cross_distance("euclidean", X, Y))

    def test_items_with_no_features_give_nan_with_a_warning(self):
        with pytest.warns(UserWarning):
            result = cross_distance("euclidean", np.empty((2, 0)), np.empty((3, 0)))
        assert result.shape == (2, 3) and np.isnan(result).all()

    def test_a_large_matrix_in_blocks(self):
        rng = np.random.default_rng(4)
        X, Y = rng.normal(size=(150, 6)), rng.normal(size=(40, 6))
        from scipy.spatial.distance import cdist
        np.testing.assert_allclose(cross_distance("euclidean", X, Y), cdist(X, Y), rtol=1e-14)
        np.testing.assert_allclose(cross_distance("cosine", X, Y), 1 - cdist(X, Y, "cosine"),
                                   rtol=1e-12, atol=1e-14)


class TestDtype:

    def test_float32_in_float32_out(self):
        X = NUMERIC.astype(np.float32)
        assert cross_distance("euclidean", X, X[:2]).dtype == np.float32
        assert pairwise_distance("euclidean", X).dtype == np.float32
        assert pairwise_distance("euclidean", X, n_jobs=2).dtype == np.float32

    def test_mixed_inputs_give_float64(self):
        assert cross_distance("euclidean", NUMERIC.astype(np.float32), NUMERIC).dtype == np.float64

    def test_asked_for(self):
        assert cross_distance("euclidean", NUMERIC, NUMERIC[:2], dtype="float32").dtype == np.float32
        assert cross_distance("euclidean", NUMERIC.astype(np.float32), NUMERIC[:2].astype(np.float32),
                              dtype=np.float64).dtype == np.float64
        assert pairwise_distance("euclidean", NUMERIC, dtype=np.float32).dtype == np.float32

    def test_only_float_types(self):
        with pytest.raises(ValueError, match="float32 or float64"):
            cross_distance("euclidean", NUMERIC, NUMERIC, dtype=int)
        with pytest.raises(ValueError, match="float32 or float64"):
            _result_dtype("float16")


class TestNearest:

    def test_a_distance_ranks_the_smallest_first(self):
        data = np.array([[0, 0], [5, 5], [1, 1], [2, 2], [-1, 0]])
        idx, values = nearest("euclidean", [0.1, 0], data, k=3)
        assert idx.tolist() == [0, 4, 2]
        _close(values, get_distance("euclidean", [0.1, 0], data)[[0, 4, 2]])

    def test_a_similarity_ranks_the_largest_first(self):
        data = np.array([[1, 0], [0, 1], [1, 1], [-1, 0]])
        idx, values = nearest("cosine", [1, 0.1], data, k=4)
        assert idx.tolist() == [0, 2, 1, 3]
        assert values[0] == pytest.approx(get_distance("cosine", [1, 0.1], [1, 0]))

    def test_ties_keep_the_order_of_the_data(self):
        data = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
        idx, _ = nearest("euclidean", [0, 0], data, k=4)
        assert idx.tolist() == [0, 1, 2, 3]

    def test_undefined_values_come_last(self):
        data = np.array([[0, 0], [1, 0], [0, 1]])
        idx, values = nearest("cosine", [1, 1], data, k=3)
        assert idx.tolist() == [1, 2, 0] and np.isnan(values[2])

    def test_a_batch_of_queries(self):
        data = NUMERIC
        queries = NUMERIC[:3] + 0.01
        idx, values = nearest("manhattan", queries, data, k=2, batch=True)
        assert idx.shape == values.shape == (3, 2)
        for q, row_idx, row_values in zip(queries, idx, values):
            single_idx, single_values = nearest("manhattan", q, data, k=2)
            np.testing.assert_array_equal(row_idx, single_idx)
            np.testing.assert_array_equal(row_values, single_values)
        assert idx[:, 0].tolist() == [0, 1, 2]

    def test_axis_one_reads_data_by_columns(self):
        idx, values = nearest("euclidean", NUMERIC[2], NUMERIC.T, k=2, axis=1)
        expected_idx, expected_values = nearest("euclidean", NUMERIC[2], NUMERIC, k=2)
        np.testing.assert_array_equal(idx, expected_idx)
        np.testing.assert_array_equal(values, expected_values)

    def test_in_parallel(self):
        rng = np.random.default_rng(6)
        data, queries = rng.normal(size=(30, 4)), rng.normal(size=(20, 4))
        serial = nearest("euclidean", queries, data, k=5, batch=True)
        parallel = nearest("euclidean", queries, data, k=5, batch=True, n_jobs=2)
        np.testing.assert_array_equal(serial[0], parallel[0])
        np.testing.assert_array_equal(serial[1], parallel[1])

    def test_strings(self):
        idx, values = nearest("jaro_winkler", "martha", ["marhta", "maria", "mark"], k=2)
        assert idx.tolist() == [0, 1]
        assert values[0] == pytest.approx(get_distance("jaro_winkler", "martha", "marhta"))
        idx, _ = nearest("edit_distance", ["kitten", "sittin"], ["sitting", "kitchen", "mitten"],
                         k=1, batch=True)
        assert idx.ravel().tolist() == [2, 0]

    def test_statistics_are_estimated_from_query_and_data(self):
        X = _data("eskin")
        _, values = nearest("eskin", X[0], X[1:], k=2)
        stats = dataset_statistics("eskin", X[:1], X[1:])
        assert values.tolist() == sorted(get_distance("eskin", X[0], X[1:], **stats),
                                         reverse=True)[:2]

    @pytest.mark.parametrize("k", [0, 6, -1])
    def test_k_is_between_one_and_the_number_of_items(self, k):
        with pytest.raises(ValueError, match="k must be between 1 and the number of items"):
            nearest("euclidean", [0, 0], np.ones((5, 2)), k=k)

    def test_a_measure_registered_at_run_time_has_no_direction(self):
        class Unknown(BaseDistance):
            @property
            def name(self):
                return "unknown"

            def compute(self, x, y=None, axis=0):
                return 0.0

        with pytest.raises(ValueError, match="larger means closer"):
            nearest(Unknown(), [0], [[0]])


class TestInputs:

    def test_a_vector_is_one_item(self):
        result = cross_distance("euclidean", [0, 0], [[3, 4], [0, 1]])
        np.testing.assert_array_equal(result, [[5.0, 1.0]])

    def test_lists_and_iterables(self):
        _close(cross_distance("euclidean", [[0, 0], [1, 1]], ((3, 4), (0, 1))),
               [[5.0, 1.0], [np.sqrt(13), 1.0]])

    def test_the_numbers_of_features_must_match(self):
        with pytest.raises(ValueError, match="same number of features: 3 vs 4"):
            cross_distance("euclidean", np.ones((2, 3)), np.ones((2, 4)))

    def test_three_dimensional_input_is_refused(self):
        with pytest.raises(ValueError, match="2-D array of items"):
            cross_distance("euclidean", np.ones((2, 2, 2)), np.ones((2, 2)))

    def test_the_axis_is_checked(self):
        with pytest.raises(ValueError):
            cross_distance("euclidean", NUMERIC, NUMERIC[:2], axis=2)

    def test_a_single_string_is_not_a_collection(self):
        with pytest.raises(TypeError, match="collection of items, not a single str"):
            cross_distance("edit_distance", "abc", ["abc"])
        with pytest.raises(TypeError, match="query must be a collection"):
            nearest("edit_distance", "abc", ["abd"], batch=True)

    def test_the_metric_is_a_name_or_an_object(self):
        with pytest.raises(TypeError, match="registered name or a distance object, not int"):
            cross_distance(3, NUMERIC, NUMERIC)
        with pytest.raises(ValueError):
            cross_distance("no_such_measure", NUMERIC, NUMERIC)

    def test_a_measure_registered_at_run_time(self, monkeypatch):
        """No metadata: the cross matrix still works, through point-to-array
        calls; nearest() refuses, since it cannot tell which way is closer."""
        from distmeasures import registry

        class Offset(BaseDistance):
            @property
            def name(self):
                return "offset"

            def compute(self, x, y=None, axis=0):
                return np.abs(np.sum(x) - np.sum(np.atleast_2d(y), axis=1))

        monkeypatch.setitem(registry.DISTANCE_REGISTRY, "offset", (__name__, "Offset"))
        monkeypatch.setitem(registry._LOADED_CLASSES, "offset", Offset)
        globals()["Offset"] = Offset
        try:
            np.testing.assert_array_equal(cross_distance("offset", [[1, 2], [0, 0]], [[3, 3]]),
                                          [[3.0], [6.0]])
            with pytest.raises(ValueError, match="larger means closer"):
                nearest("offset", [1, 2], [[3, 3]])
        finally:
            del globals()["Offset"]

    def test_an_instance_with_its_own_parameters(self):
        metric = _load_distance_class("minkowski")(p=1)
        _close(cross_distance(metric, NUMERIC[:2], NUMERIC[2:]),
               cross_distance("manhattan", NUMERIC[:2], NUMERIC[2:]))

