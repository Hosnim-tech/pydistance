# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Registry-driven sweeps over the paths ordinary use never reaches.

The per-family suites exercise each metric on well-formed data. That leaves the
guards and fallbacks largely untouched: empty inputs, degenerate contingency
tables, the array-to-point argument swap, and the identity properties. Those are
exactly the branches a refactor is most likely to break silently, so they are
swept here from the registry rather than listed by hand.
"""

import importlib
import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.registry import DISTANCE_REGISTRY


def _family(name):
    return DISTANCE_REGISTRY[name][0].split(".")[1]


def _load(name):
    module_path, class_name = DISTANCE_REGISTRY[name]
    return getattr(importlib.import_module(module_path), class_name)


ALL_METRICS = sorted(DISTANCE_REGISTRY)
BINARY = [n for n in ALL_METRICS if _family(n) == "binary"]
NUMERIC = [n for n in ALL_METRICS if _family(n) == "numeric"]
CATEGORICAL = [n for n in ALL_METRICS if _family(n) == "categorical"]
ANGULAR = [n for n in ALL_METRICS if _family(n) == "angular"]
ARRAY_FAMILIES = BINARY + NUMERIC + CATEGORICAL + ANGULAR

#: Metrics needing an argument that has no sensible default in a sweep.
SWEEP_KWARGS = {"minkowski": {"p": 3}, "l1_log": {"epsilon": 1e-8}}
#: seuclidean needs a variance vector sized to the data, supplied per test.
NEEDS_VARIANCES = {"seuclidean"}


def _sample(name, rows=4, cols=5):
    """Well-formed input for a metric's family."""
    rng = np.random.default_rng(11)
    if _family(name) == "binary":
        return rng.integers(0, 2, (rows, cols)), rng.integers(0, 2, (rows, cols))
    if _family(name) == "categorical":
        return rng.integers(0, 3, (rows, cols)), rng.integers(0, 3, (rows, cols))
    return rng.random((rows, cols)) + 0.5, rng.random((rows, cols)) + 0.5


def _call(name, *args, **kwargs):
    call = dict(SWEEP_KWARGS.get(name, {}))
    call.update(kwargs)
    if name in NEEDS_VARIANCES and "V" not in call:
        call["V"] = np.ones(np.shape(args[0])[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return get_distance(name, *args, **call)


#: Metrics that compose their name from the base metric they wrap, so they
#: report e.g. "local_rca" rather than "local". Everything else must report
#: exactly the key it is registered under.
COMPOSING_NAME = {"kernel", "local"}


class TestMetricIdentity:
    """Every metric must report the name it is registered under."""

    @pytest.mark.parametrize("name", ALL_METRICS)
    def test_name_property_matches_registry_key(self, name):
        reported = _load(name)().name
        if name in COMPOSING_NAME:
            assert reported.startswith(f"{name}_"), (
                f"{name} composes its name from its base metric, so it should "
                f"still be prefixed with {name!r}; got {reported!r}"
            )
        else:
            assert reported == name

    def test_composed_name_reflects_the_wrapped_metric(self):
        """The two composing metrics must actually vary with their base."""
        from distmeasures.learned.local import LocalAdaptiveMetricDistance
        assert LocalAdaptiveMetricDistance(base_metric="rca").name == "local_rca"
        assert LocalAdaptiveMetricDistance(base_metric="nca").name == "local_nca"

    def test_registry_keys_are_unique(self):
        assert len(set(DISTANCE_REGISTRY)) == len(DISTANCE_REGISTRY)


class TestArrayToPointMode:
    """x 2-D against y 1-D routes through a distinct branch from its mirror."""

    @pytest.mark.parametrize("name", ARRAY_FAMILIES)
    def test_array_to_point_returns_one_value_per_row(self, name):
        x, y = _sample(name)
        result = np.asarray(_call(name, x, y[0]))
        assert result.shape == (x.shape[0],)

    @pytest.mark.parametrize("name", ARRAY_FAMILIES)
    def test_array_to_point_agrees_with_point_to_array(self, name):
        """These metrics are symmetric, so swapping the arguments must not
        change the answer."""
        x, y = _sample(name)
        forward = np.asarray(_call(name, x, y[0]), dtype=float)
        mirrored = np.asarray(_call(name, y[0], x), dtype=float)
        np.testing.assert_allclose(forward, mirrored, rtol=1e-12, atol=1e-12)


class TestEmptyInputs:
    """Zero-attribute inputs must return NaN with a warning, never crash."""

    @pytest.mark.parametrize("name", BINARY + CATEGORICAL)
    def test_empty_point_to_point(self, name):
        empty = np.empty(0, dtype=int)
        assert np.isnan(np.asarray(_call(name, empty, empty), dtype=float)).all()

    @pytest.mark.parametrize("name", BINARY + CATEGORICAL)
    def test_empty_warns(self, name):
        empty = np.empty(0, dtype=int)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            get_distance(name, empty, empty)
        assert caught, f"{name} returned silently on empty input"

    @pytest.mark.parametrize("name", BINARY)
    def test_zero_attribute_rows(self, name):
        """Rows that exist but carry no attributes at all."""
        zero_width = np.empty((3, 0), dtype=int)
        result = np.asarray(_call(name, zero_width, zero_width), dtype=float)
        assert np.isnan(result).all() or result.size == 0

    @pytest.mark.parametrize("name", BINARY)
    def test_zero_attribute_pairwise(self, name):
        zero_width = np.empty((3, 0), dtype=int)
        result = np.asarray(_call(name, zero_width), dtype=float)
        assert result.size == 0 or np.isnan(result).all()


class TestDegenerateBinaryTables:
    """Contingency tables where one or more cells vanish."""

    @pytest.mark.parametrize("name", BINARY)
    def test_identical_vectors_agree_across_modes(self, name):
        """Self-comparison must give the same answer whichever mode computes it.

        Asserting a specific value would be wrong here - the binary family
        disagrees about what a self-comparison means, and a few return NaN for
        degenerate tables - but every metric must at least be consistent with
        itself.
        """
        x = np.array([1, 0, 1, 1, 0])
        direct = np.asarray(_call(name, x, x), dtype=float)
        via_array = np.asarray(_call(name, x, x[np.newaxis, :]), dtype=float)
        np.testing.assert_allclose(direct, via_array.ravel()[0],
                                   rtol=1e-12, atol=1e-12, equal_nan=True)

    @pytest.mark.parametrize("name", BINARY)
    def test_all_zero_vectors(self, name):
        x = np.zeros(6, dtype=int)
        _call(name, x, x)

    @pytest.mark.parametrize("name", BINARY)
    def test_all_one_vectors(self, name):
        x = np.ones(6, dtype=int)
        _call(name, x, x)

    @pytest.mark.parametrize("name", BINARY)
    def test_exact_opposites(self, name):
        x = np.array([1, 1, 1, 0, 0, 0])
        _call(name, x, 1 - x)

    @pytest.mark.parametrize("name", BINARY)
    def test_single_row_pairwise_is_one_by_one(self, name):
        result = np.asarray(_call(name, np.array([[1, 0, 1, 1]])), dtype=float)
        assert result.shape == (1, 1)


class TestSingleSampleAndSingleFeature:

    @pytest.mark.parametrize("name", ARRAY_FAMILIES)
    def test_single_feature_columns(self, name):
        x, y = _sample(name, rows=3, cols=1)
        assert np.asarray(_call(name, x, y)).shape == (3,)

    @pytest.mark.parametrize("name", ARRAY_FAMILIES)
    def test_two_rows_pairwise_is_symmetric(self, name):
        x, _ = _sample(name, rows=2, cols=4)
        matrix = np.asarray(_call(name, x), dtype=float)
        assert matrix.shape == (2, 2)
        finite = np.isfinite(matrix)
        np.testing.assert_allclose(matrix[finite], matrix.T[finite],
                                   rtol=1e-12, atol=1e-12)


class TestInvalidInput:

    @pytest.mark.parametrize("name", ALL_METRICS[:12])
    def test_unsupported_type_raises(self, name):
        with pytest.raises((TypeError, ValueError)):
            get_distance(name, object(), object())

    @pytest.mark.parametrize("name", ARRAY_FAMILIES)
    def test_mismatched_widths_raise(self, name):
        x, _ = _sample(name, rows=3, cols=5)
        y, _ = _sample(name, rows=3, cols=4)
        with pytest.raises(ValueError):
            _call(name, x, y)

    @pytest.mark.parametrize("axis", [-1, 2, 99])
    def test_invalid_axis_rejected(self, axis):
        x = np.array([[1.0, 2.0], [3.0, 4.0]])
        with pytest.raises(ValueError):
            get_distance("euclidean", x, x, axis=axis)

    def test_unknown_metric_name(self):
        with pytest.raises((KeyError, ValueError)):
            get_distance("no_such_metric", np.array([1.0]), np.array([1.0]))


class TestBinaryInputValidation:

    @pytest.mark.parametrize("name", BINARY)
    def test_non_binary_values_rejected(self, name):
        """The binary family must refuse values outside {0, 1} rather than
        silently coercing them."""
        bad = np.array([0, 1, 2, 1])
        with pytest.raises(ValueError):
            _call(name, bad, bad)
