# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Coverage for the chunked pairwise path and the flat array-to-array branch.

Both are real code that ordinary calls miss for structural reasons rather than
because they are dead:

* The chunked strategy is chosen by available memory, so a test-sized input
  always takes the broadcasting path. Forcing the chooser reaches the chunked
  branch and its point-to-array callback.
* ``_compute_array_to_array`` carries a 1-D branch, but get_computation_mode
  routes a 1-D pair to point_to_point, so dispatch only ever hands it 2-D. It
  stays reachable by direct or subclass call.

An earlier pass classified both as unreachable. That was wrong: the probe
patched each metric's own module, which misses the metrics that inherit
``_compute_pairwise`` from a shared base and read the chooser from there.
"""

import importlib
import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.registry import DISTANCE_REGISTRY

BINARY = sorted(n for n, (m, _) in DISTANCE_REGISTRY.items()
                if m.split(".")[1] == "binary")
CATEGORICAL = sorted(n for n, (m, _) in DISTANCE_REGISTRY.items()
                     if m.split(".")[1] == "categorical")
FAMILY = BINARY + CATEGORICAL


def _family_of(name):
    return DISTANCE_REGISTRY[name][0].split(".")[1]


def _load(name):
    module_path, class_name = DISTANCE_REGISTRY[name]
    return getattr(importlib.import_module(module_path), class_name)()


def _sample(name, rows=10):
    rng = np.random.default_rng(77)
    if _family_of(name) == "binary":
        return rng.integers(0, 2, (rows, 6))
    return rng.integers(0, 3, (rows, 5))


def _force_chunked(name):
    """Patch every module whose chooser this metric might consult.

    A metric that inherits _compute_pairwise reads the chooser from the base
    module, not its own, so both have to be covered.
    """
    module_path, _ = DISTANCE_REGISTRY[name]
    candidates = [importlib.import_module(module_path)]
    cls = _load(name).__class__
    pairwise = getattr(cls, "_compute_pairwise", None)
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


class TestChunkedPairwiseAgreesWithBroadcasting:
    """The two strategies differ in memory profile, never in result."""

    @pytest.mark.parametrize("name", FAMILY)
    def test_forced_chunked_matches(self, name):
        data = _sample(name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            broadcast = np.asarray(get_distance(name, data), dtype=float)
            patched = _force_chunked(name)
            assert patched, f"no memory-strategy chooser found for {name}"
            try:
                chunked = np.asarray(get_distance(name, data), dtype=float)
            finally:
                _restore(patched)
        np.testing.assert_allclose(broadcast, chunked, rtol=1e-12, atol=1e-12,
                                   equal_nan=True)

    @pytest.mark.parametrize("name", FAMILY)
    def test_chunked_result_is_symmetric(self, name):
        data = _sample(name, rows=8)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            patched = _force_chunked(name)
            try:
                matrix = np.asarray(get_distance(name, data), dtype=float)
            finally:
                _restore(patched)
        finite = np.isfinite(matrix)
        np.testing.assert_allclose(matrix[finite], matrix.T[finite],
                                   rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("name", FAMILY)
    def test_chunked_handles_a_degenerate_input(self, name):
        """All-identical rows leave a degenerate contingency table on the
        chunked path too."""
        rows = np.zeros((6, 5), dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            patched = _force_chunked(name)
            try:
                matrix = np.asarray(get_distance(name, rows), dtype=float)
            finally:
                _restore(patched)
        assert matrix.shape == (6, 6)


class TestPointToArrayCallback:
    """The callback the chunked path drives, exercised on its own."""

    @pytest.mark.parametrize("name", BINARY)
    def test_callback_matches_the_public_point_to_array(self, name):
        metric = _load(name)
        callback = getattr(metric, "_point_to_array_similarity_func", None)
        if callback is None:
            pytest.skip(f"{name} has no point-to-array callback")
        data = _sample(name, rows=6).astype(bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            direct = np.asarray(callback(data[0], data), dtype=float)
            public = np.asarray(get_distance(name, data[0].astype(int),
                                             data.astype(int)), dtype=float)
        np.testing.assert_allclose(direct, public, rtol=1e-12, atol=1e-12,
                                   equal_nan=True)

    @pytest.mark.parametrize("name", BINARY)
    def test_callback_accepts_a_row_shaped_point(self, name):
        """The chunked driver may hand it either a flat vector or a 1-row
        matrix; both must give the same answer."""
        metric = _load(name)
        callback = getattr(metric, "_point_to_array_similarity_func", None)
        if callback is None:
            pytest.skip(f"{name} has no point-to-array callback")
        data = _sample(name, rows=5).astype(bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            flat = np.asarray(callback(data[0], data), dtype=float)
            as_row = np.asarray(callback(data[0][np.newaxis, :], data), dtype=float)
        np.testing.assert_allclose(flat, as_row, rtol=1e-12, atol=1e-12,
                                   equal_nan=True)


class TestFlatArrayToArray:
    """The 1-D branch dispatch never takes, kept for direct and subclass use."""

    @pytest.mark.parametrize("name", FAMILY)
    def test_flat_input_agrees_with_point_to_point(self, name):
        """Comparing two flat vectors is a point-to-point comparison; the two
        entry points must not disagree about it."""
        metric = _load(name)
        binary = _family_of(name) == "binary"
        x = np.array([1, 0, 1, 1, 0, 1])
        y = np.array([1, 1, 0, 1, 0, 0])
        if binary:
            x, y = x.astype(bool), y.astype(bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            point = float(np.asarray(metric._compute_point_to_point(x, y), dtype=float))
            flat = np.asarray(metric._compute_array_to_array(x, y), dtype=float)
        assert point == pytest.approx(float(flat.ravel()[0]), nan_ok=True)

    @pytest.mark.parametrize("name", FAMILY)
    def test_flat_input_returns_a_single_value(self, name):
        metric = _load(name)
        x = np.array([1, 0, 1, 1])
        if _family_of(name) == "binary":
            x = x.astype(bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(metric._compute_array_to_array(x, x), dtype=float)
        assert result.size == 1

    @pytest.mark.parametrize("name", FAMILY)
    def test_two_dimensional_input_returns_one_value_per_row(self, name):
        metric = _load(name)
        data = _sample(name, rows=4)
        if _family_of(name) == "binary":
            data = data.astype(bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = np.asarray(metric._compute_array_to_array(data, data), dtype=float)
        assert result.shape == (4,)
