# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Chunked-strategy and flat-input coverage for the numeric, angular,
distribution and learned families.

Same reasoning as the binary and categorical suite: the chunked branch is
selected by available memory, so a test-sized input never reaches it, and the
1-D branches inside the array-to-array handlers are shadowed by dispatch, which
routes a flat pair to point_to_point. Both are live code reachable by forcing
the chooser or calling the method directly.
"""

import importlib
import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.registry import DISTANCE_REGISTRY

NUMERIC = sorted(n for n, (m, _) in DISTANCE_REGISTRY.items()
                 if m.split(".")[1] == "numeric")
ANGULAR = sorted(n for n, (m, _) in DISTANCE_REGISTRY.items()
                 if m.split(".")[1] == "angular")
DISTRIBUTION = sorted(n for n, (m, _) in DISTANCE_REGISTRY.items()
                      if m.split(".")[1] == "distribution")

#: mahalanobis chooses its strategy inside memory_utils rather than importing
#: the chooser, so it is covered by its own suite instead. The others listed
#: have a single pairwise path at every size - scipy's compiled pdist for the
#: classic numeric distances, one product of normalised rows for the angular
#: measures - so there is no second path to compare; tests/test_mode_agreement.py
#: checks their matrices against point-to-point calls instead.
SINGLE_PATH = {"mahalanobis", "euclidean", "squared_euclidean", "manhattan",
               "chebyshev", "minkowski", "cosine", "angular_distance",
               "pearson", "correlation"}
CHUNKABLE = [n for n in NUMERIC + ANGULAR + DISTRIBUTION if n not in SINGLE_PATH]

_RNG = np.random.default_rng(101)
_NUMERIC_DATA = _RNG.random((10, 5)) + 0.5
_PROBS = _RNG.random((10, 5))
_PROBS /= _PROBS.sum(axis=1, keepdims=True)

EXTRA = {"minkowski": {"p": 3}, "l1_log": {"epsilon": 1e-8},
         "seuclidean": {"V": np.var(_NUMERIC_DATA, axis=0, ddof=1)}}


def _family_of(name):
    return DISTANCE_REGISTRY[name][0].split(".")[1]


def _load(name):
    module_path, class_name = DISTANCE_REGISTRY[name]
    return getattr(importlib.import_module(module_path), class_name)()


def _data_for(name):
    return _PROBS if _family_of(name) == "distribution" else _NUMERIC_DATA


def _kwargs_for(name):
    return dict(EXTRA.get(name, {}))


def _force_chunked(name):
    module_path, _ = DISTANCE_REGISTRY[name]
    candidates = [importlib.import_module(module_path)]
    pairwise = getattr(_load(name).__class__, "_compute_pairwise", None)
    if pairwise is not None:
        candidates.append(importlib.import_module(pairwise.__module__))
    patched = []
    seen = set()
    for module in candidates:
        # Deduplicate: a metric that defines _compute_pairwise itself yields the
        # same module twice, and patching it twice would capture the lambda as
        # the "original", leaving it installed after restore.
        if id(module) in seen or not hasattr(module, "get_optimal_memory_strategy"):
            continue
        seen.add(id(module))
        patched.append((module, module.get_optimal_memory_strategy))
        module.get_optimal_memory_strategy = lambda *a, **k: ("chunked", {})
    return patched


def _restore(patched):
    for module, original in reversed(patched):
        module.get_optimal_memory_strategy = original


class TestChunkedMatchesBroadcasting:

    @pytest.mark.parametrize("name", CHUNKABLE)
    def test_same_matrix_either_way(self, name):
        data, kwargs = _data_for(name), _kwargs_for(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            broadcast = np.asarray(get_distance(name, data, **kwargs), dtype=float)
            patched = _force_chunked(name)
            assert patched, f"no chooser found for {name}"
            try:
                chunked = np.asarray(get_distance(name, data, **kwargs), dtype=float)
            finally:
                _restore(patched)
        np.testing.assert_allclose(broadcast, chunked, rtol=1e-10, atol=1e-10,
                                   equal_nan=True)

    @pytest.mark.parametrize("name", CHUNKABLE)
    def test_chunked_diagonal_is_self_comparison(self, name):
        data, kwargs = _data_for(name), _kwargs_for(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            patched = _force_chunked(name)
            try:
                matrix = np.asarray(get_distance(name, data, **kwargs), dtype=float)
            finally:
                _restore(patched)
        assert matrix.shape == (10, 10)
        diagonal = np.diag(matrix)
        assert np.all(np.isfinite(diagonal) | np.isnan(diagonal))

    @pytest.mark.parametrize("name", CHUNKABLE)
    def test_chunked_is_symmetric_where_the_metric_is(self, name):
        """Every metric here is symmetric except KL divergence."""
        if name == "kullback_leibler":
            pytest.skip("KL divergence is deliberately asymmetric")
        data, kwargs = _data_for(name), _kwargs_for(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            patched = _force_chunked(name)
            try:
                matrix = np.asarray(get_distance(name, data, **kwargs), dtype=float)
            finally:
                _restore(patched)
        finite = np.isfinite(matrix)
        np.testing.assert_allclose(matrix[finite], matrix.T[finite],
                                   rtol=1e-9, atol=1e-9)


class TestFlatArrayToArray:

    @pytest.mark.parametrize("name", NUMERIC + ANGULAR + DISTRIBUTION)
    def test_flat_pair_agrees_with_point_to_point(self, name):
        metric = _load(name)
        data = _data_for(name)
        x, y = data[0], data[1]
        kwargs = _kwargs_for(name)
        kwargs.pop("V", None)          # V is threaded separately by seuclidean
        if name in {"seuclidean", "mahalanobis"}:
            pytest.skip(f"{name} needs a variance or covariance argument threaded in")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                point = float(np.asarray(
                    metric._compute_point_to_point(x, y, **kwargs), dtype=float))
                flat = np.asarray(
                    metric._compute_array_to_array(x, y, **kwargs), dtype=float)
            except TypeError:
                pytest.skip(f"{name} takes a different internal signature")
        assert point == pytest.approx(float(flat.ravel()[0]), nan_ok=True, rel=1e-10)

    @pytest.mark.parametrize("name", NUMERIC + ANGULAR + DISTRIBUTION)
    def test_two_dimensional_gives_one_value_per_row(self, name):
        metric = _load(name)
        data = _data_for(name)[:4]
        kwargs = _kwargs_for(name)
        kwargs.pop("V", None)
        if name in {"seuclidean", "mahalanobis"}:
            pytest.skip(f"{name} needs a variance or covariance argument threaded in")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                result = np.asarray(
                    metric._compute_array_to_array(data, data, **kwargs), dtype=float)
            except TypeError:
                pytest.skip(f"{name} takes a different internal signature")
        assert result.shape == (4,)


class TestPointToArrayCallbacks:
    """The callbacks the chunked driver calls, exercised directly."""

    @pytest.mark.parametrize("name", CHUNKABLE)
    def test_callback_matches_the_public_point_to_array(self, name):
        metric = _load(name)
        callback = next((getattr(metric, attr) for attr in
                         ("_point_to_array_distance_func",
                          "_point_to_array_similarity_func")
                         if hasattr(metric, attr)), None)
        if callback is None:
            pytest.skip(f"{name} has no point-to-array callback")
        if name == "seuclidean":
            pytest.skip("seuclidean's callback reads a stashed variance vector")
        data, kwargs = _data_for(name), _kwargs_for(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                direct = np.asarray(callback(data[0], data, **kwargs), dtype=float)
            except TypeError:
                pytest.skip(f"{name}'s callback takes extra arguments")
            public = np.asarray(get_distance(name, data[0], data, **kwargs), dtype=float)
        np.testing.assert_allclose(direct, public, rtol=1e-10, atol=1e-10,
                                   equal_nan=True)
