# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The metadata of every measure agrees with what the measure does.

nearest(), the scikit-learn adapter and compare_metrics() rank by `kind` and
convert by `conversion`, so a wrong entry ranks results backwards without any
error. Each claim is therefore checked against the measure itself, on the
same data the mode-agreement sweep uses: the value at identity, the range,
symmetry, and the triangle inequality for the measures said to be metrics.
"""

import importlib
import itertools
import math
import re
import warnings

import numpy as np
import pytest

from distmeasures import metadata
from distmeasures.metadata import (CONVERSIONS, FAMILIES, MetricInfo, find_metrics,
                                   get_metric_info, to_distance)
from distmeasures.registry import DISTANCE_REGISTRY, _load_distance_class
from test_mode_agreement import FITTED_NAMES, LEARNED, _d, _data, _kwargs

NAMES = sorted(DISTANCE_REGISTRY)
TOL = 1e-9
# Similarities whose largest value is not at identity: an inner product grows
# with the length of the vectors. Their metadata says so, and they have no
# conversion to a distance.
NOT_LARGEST_AT_IDENTITY = {"inner_product"}


@pytest.fixture(scope="module")
def fitted():
    """The learned metrics, fitted as the mode-agreement sweep fits them."""
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    X, y = X[::5], y[::5]
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in LEARNED:
            kwargs = {"n_regions": 2, "random_state": 0} if name == "local" else {}
            models[name] = _load_distance_class(name)(**kwargs).fit(X, y)
    return models, X[:8]


def _values(name, fitted):
    """The items and a function computing the measure between two of them."""
    if name in LEARNED:
        models, X = fitted
        model = models[name]
        return list(X), lambda a, b: float(model.compute(a, b))
    data = _data(name)
    return list(data), lambda a, b: float(_d(name, a, b))


def _quiet(function):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function()


# --- The table itself --------------------------------------------------------

def test_every_registered_measure_is_described_and_nothing_else():
    described = set(metadata._table())
    assert described == set(DISTANCE_REGISTRY)


@pytest.mark.parametrize("name", NAMES)
def test_the_entry_names_the_family_and_function_of_the_measure(name):
    info = get_metric_info(name)
    module = DISTANCE_REGISTRY[name][0]
    assert module.split(".")[1] == info.family
    family = importlib.import_module(f"distmeasures.{info.family}")
    assert callable(getattr(family, info.function))
    assert info.reference


# --- Claims against behaviour ------------------------------------------------

@pytest.mark.parametrize("name", sorted(set(NAMES) - FITTED_NAMES))
def test_kind_identity_and_range(name, fitted):
    info = get_metric_info(name)
    items, d = _values(name, fitted)
    low, high = info.range
    for a, b in itertools.combinations(items[:5], 2):
        same, other = _quiet(lambda: d(a, a)), _quiet(lambda: d(a, b))
        if info.identity is not None:
            assert same == pytest.approx(info.identity, abs=1e-12) or same == info.identity
        if info.kind == "distance":
            assert same <= other
        elif name not in NOT_LARGEST_AT_IDENTITY:
            assert same >= other
        for value in (same, other):
            assert math.isnan(value) or low - TOL <= value <= high + TOL, (value, info.range)


@pytest.mark.parametrize("name", sorted(set(NAMES) - FITTED_NAMES))
def test_symmetry(name, fitted):
    info = get_metric_info(name)
    items, d = _values(name, fitted)
    pairs = list(itertools.combinations(items[:6], 2))
    asymmetric = [(a, b) for a, b in pairs
                  if not np.isclose(_quiet(lambda: d(a, b)), _quiet(lambda: d(b, a)), equal_nan=True)]
    if info.symmetric:
        assert not asymmetric
    else:
        assert asymmetric, f"{name} is said to be asymmetric, but every pair here is symmetric"


METRICS = [n for n in NAMES if n in DISTANCE_REGISTRY and n not in FITTED_NAMES]


@pytest.mark.parametrize("name", METRICS)
def test_metrics_satisfy_the_triangle_inequality(name, fitted):
    info = get_metric_info(name)
    if not info.metric:
        pytest.skip("not claimed to be a metric")
    items, d = _values(name, fitted)
    items = items[:6]
    table = _quiet(lambda: [[d(a, b) for b in items] for a in items])
    for i, j, k in itertools.permutations(range(len(items)), 3):
        assert table[i][k] <= table[i][j] + table[j][k] + TOL * max(1.0, table[i][k])


# Distances that are not metrics, with a triple from the measure's own family
# data that shows it. Checking the counterexample keeps the False honest.
COUNTEREXAMPLES = {
    "squared_euclidean": ([0.0], [1.0], [2.0]),
    "bray_curtis": ([1.0, 0.0], [1.0, 1.0], [0.0, 1.0]),
    "chi_squared": ([0.0], [1.0], [2.0]),
    "jeffrey": ([0.9, 0.1], [0.5, 0.5], [0.1, 0.9]),
    "bhattacharyya": ([0.9, 0.1], [0.5, 0.5], [0.1, 0.9]),
    "damerau_levenshtein": ("ca", "ac", "abc"),
    # Missing values: x and y share only the income, y and z only the size,
    # and x and z only the age, on which they are a full range apart.
    "gower": ([25, 31000.0, np.nan, None, None], [np.nan, 31000.0, 0, None, None],
              [58, np.nan, 0, None, None]),
}


@pytest.mark.parametrize("name", sorted(COUNTEREXAMPLES))
def test_non_metrics_have_a_triangle_counterexample(name):
    assert not get_metric_info(name).metric
    x, y, z = COUNTEREXAMPLES[name]
    kw = _kwargs(name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert get_distance_(name, x, z, kw) > get_distance_(name, x, y, kw) + get_distance_(name, y, z, kw)


def get_distance_(name, a, b, kw):
    from distmeasures import get_distance
    return get_distance(name, a, b, **kw)


@pytest.mark.parametrize("name", sorted(set(find_metrics(kind="similarity")) - FITTED_NAMES))
def test_a_converted_similarity_is_zero_at_identity_when_identity_is_the_maximum(name, fitted):
    info = get_metric_info(name)
    items, d = _values(name, fitted)
    a, b = items[0], items[1]
    if info.conversion is None:
        with pytest.raises(ValueError, match="no upper bound"):
            to_distance(name, 0.5)
        return
    converted = to_distance(name, np.array([_quiet(lambda: d(a, a)), _quiet(lambda: d(a, b))]))
    assert converted[0] <= converted[1]
    if info.identity is not None and info.identity == info.range[1]:
        assert converted[0] == pytest.approx(0.0, abs=1e-12)


# --- The functions -----------------------------------------------------------

def test_get_metric_info_forgives_case_and_dashes_and_names_the_unknown():
    assert get_metric_info("Jaro-Winkler").name == "jaro_winkler"
    with pytest.raises(ValueError, match="Did you mean 'euclidean'"):
        get_metric_info("euclidian")


def test_a_measure_registered_at_run_time_has_no_metadata():
    from distmeasures import register_distance
    from distmeasures.numeric.euclidean import EuclideanDistance
    register_distance("my_euclidean_for_metadata", EuclideanDistance)
    try:
        with pytest.raises(ValueError, match="registered at run time"):
            get_metric_info("my_euclidean_for_metadata")
    finally:
        DISTANCE_REGISTRY.pop("my_euclidean_for_metadata")


def test_as_dict_and_higher_is_closer():
    info = get_metric_info("cole")
    assert info.as_dict()["kind"] == "similarity" and info.higher_is_closer
    assert not get_metric_info("euclidean").higher_is_closer


def test_find_metrics_filters_and_keeps_manual_order():
    assert "euclidean" in find_metrics(family="numeric", kind="distance", metric=True)
    assert "squared_euclidean" not in find_metrics(family="numeric", metric=True)
    assert find_metrics(symmetric=False) == [n for n in find_metrics() if not get_metric_info(n).symmetric]
    assert set(find_metrics(family=["binary", "angular"])) == \
        set(find_metrics(family="binary")) | set(find_metrics(family="angular"))
    assert set(find_metrics(input="trees")) == {"tree_edit"}
    order = [FAMILIES.index(get_metric_info(n).family) for n in find_metrics()]
    assert order == sorted(order)
    with pytest.raises(ValueError, match="Unknown family"):
        find_metrics(family="numerics")
    with pytest.raises(ValueError, match="Unknown kind"):
        find_metrics(kind="dissimilarity")


def test_to_distance_by_each_rule():
    assert to_distance("euclidean", 2.5) == 2.5
    assert to_distance("jaccard", 0.25) == 0.75
    assert to_distance("cosine", -1.0) == 1.0
    np.testing.assert_allclose(to_distance("pearson", np.array([1.0, 0.0])), [0.0, 0.5])
    assert isinstance(to_distance("jaccard", np.float64(0.5)), float)
    assert np.isnan(to_distance("jaccard", np.nan))


def test_max_minus_s(monkeypatch):
    entry = MetricInfo(name="bounded", family="numeric", kind="similarity", range=(0.0, 3.0),
                       symmetric=True, metric=False, input="vectors", reference="r",
                       function="f", conversion="max-s")
    monkeypatch.setitem(metadata._TABLE, "bounded", metadata._check(entry))
    monkeypatch.setitem(DISTANCE_REGISTRY, "bounded", ("x", "y"))
    assert to_distance("bounded", 1.0) == 2.0


BAD = [
    (dict(kind="closeness"), "kind"),
    (dict(range=(1.0, 0.0)), "empty"),
    (dict(kind="similarity", metric=True), "cannot be a metric"),
    (dict(symmetric=False, metric=True), "a metric is symmetric"),
    (dict(kind="similarity", conversion="exp(-s)"), "conversion 'exp(-s)'"),
    (dict(conversion="1-s"), "a distance needs no conversion"),
    (dict(kind="similarity", range=(0.0, 2.0), conversion="1-s"), "maximum of 1"),
    (dict(kind="similarity", range=(0.0, math.inf), conversion="max-s"), "finite maximum"),
]


@pytest.mark.parametrize(("change", "message"), BAD)
def test_a_contradictory_entry_is_rejected(change, message):
    fields = dict(name="bad", family="numeric", kind="distance", range=(0.0, 1.0), symmetric=True,
                  metric=False, input="vectors", reference="r", function="f")
    fields.update(change)
    with pytest.raises(ValueError, match=re.escape(message)):
        metadata._check(MetricInfo(**fields))


def test_conversions_are_documented():
    assert set(CONVERSIONS) == {"1-s", "(1-s)/2", "max-s"}
