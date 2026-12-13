# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Every registered metric gives the same value for a pair in every mode.

The four modes are four routes to one number: d(X[i], Y[j]) must not depend on
whether it was asked for alone, as a row of a point-to-array call, as an
element of an array-to-array call or as a cell of a pairwise matrix. A
measure whose axis convention differed between modes would break this, and
testing each mode on its own would not notice. Here each mode is compared with a loop of point-to-point calls, for every name
in the registry, so a metric added later is checked without being listed.

Metrics on sequences (the string and structure metrics and NCD) take a list as
a collection only in pairwise mode: a list is itself a sequence, so it cannot
also be read as an array of points. For them pairwise is compared with the
loop. The learned metrics need fitting and are checked at the end.

Alongside: identity of indiscernibles. A distance is exactly 0 from an object
to itself and positive between two distinct objects; a similarity separates
them too, which an assignment cost alone would not: it can be 0 for
different graphs.
"""

import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from distmeasures.registry import DISTANCE_REGISTRY, _load_distance_class
from distmeasures.utils import (
    compute_attribute_frequencies,
    compute_attribute_probabilities,
    get_attribute_distinct_counts,
)

FAMILY = {name: _load_distance_class(name).__module__.split(".")[1]
          for name in DISTANCE_REGISTRY}

_rng = np.random.default_rng(20261211)
NUMERIC = _rng.normal(size=(6, 4))
POSITIVE = np.abs(NUMERIC) + 0.1
BINARY = _rng.integers(0, 2, (6, 7))
CATEGORICAL = _rng.integers(0, 3, (6, 5))
DISTRIBUTION = POSITIVE / POSITIVE.sum(axis=1, keepdims=True)
# For the information measures each row is one discrete variable observed
# twelve times: they compare variables, so a row is the unit of comparison.
VARIABLES = _rng.integers(0, 3, (6, 12))

STRINGS = ["kitten", "sitting", "mitten", "bitten", "fitting", "knitting"]
TREES = [("A", []), ("A", [("B", [])]), ("A", [("B", []), ("C", [])]),
         ("X", [("Y", [("Z", [])])]), ("B", [("A", [])]), ("A", [("C", [])])]
GRAPHS = [{"A": []}, {"A": ["B"], "B": ["A"]},
          {"A": ["B", "C"], "B": ["A"], "C": ["A"]},
          {"A": ["B"], "B": ["A", "C"], "C": ["B"]},
          {"X": ["Y"], "Y": ["X"]}, {"A": [], "B": []}]

POSITIVE_ONLY = {"chi_squared", "l1_log", "bray_curtis", "soergel", "canberra"}
INFORMATION_ARRAYS = {"mutual_information", "joint_entropy", "variation_of_information"}

# The later families declare their test data in their own block below:
#   FAMILY_DATA[family]   the items every mode compares (an array of rows, or a
#                         list of sequences for a sequence family);
#   NAME_DATA[name]       the same for one measure whose family data does not suit it;
#   FAMILY_KWARGS[name]   keyword arguments fixed for every call to name;
#   SEQUENCE_FAMILIES     families whose items are sequences, compared point to
#                         point and pairwise only, as the structure family is;
#   FITTED_NAMES          names that must be fitted first, as the learned are;
#   NEW_SIMILARITIES      names where larger means more alike.
FAMILY_DATA: dict = {}
NAME_DATA: dict = {}
FAMILY_KWARGS: dict = {}
SEQUENCE_FAMILIES = {"structure"}
FITTED_NAMES: set = set()
NEW_SIMILARITIES: set = set()

# -- mixed: begin --
# Records of age, income, an ordinal size (ranked 0 to 2), a colour and a
# flag. They are complete, so that the identity and range claims hold for
# them; missing values are tested in test_mixed.py.
MIXED = np.array([[25, 31000.0, 0, "red", 0], [40, 52000.0, 2, "blue", 1],
                  [33, 47000.0, 1, "blue", 1], [58, 39000.0, 2, "green", 0],
                  [47, 88000.0, 1, "red", 1], [29, 26000.0, 0, "green", 0]], dtype=object)
MIXED_TYPES = ["numeric", "numeric", "ordinal", "categorical", "binary"]
MIXED_RANGES = [33.0, 62000.0, 2.0, np.nan, np.nan]
FAMILY_DATA["mixed"] = MIXED
FAMILY_KWARGS["gower"] = {"feature_types": MIXED_TYPES, "ranges": MIXED_RANGES}
FAMILY_KWARGS["heom"] = {"feature_types": MIXED_TYPES, "ranges": MIXED_RANGES}
# HVDM learns from labelled records, as the learned metrics do.
FITTED_NAMES.add("hvdm")
# -- mixed: end --

# -- sample: begin --
# Univariate samples of different sizes from different distributions.
_samples = np.random.default_rng(20131)
FAMILY_DATA["sample"] = [_samples.normal(0, 1, 8), _samples.normal(0.5, 1, 11),
                         _samples.normal(0, 2, 6), _samples.exponential(1, 9),
                         _samples.uniform(-1, 3, 7), _samples.normal(2, 0.5, 10)]
SEQUENCE_FAMILIES.add("sample")
# -- sample: end --

# -- text: begin --
# Multi-word strings with shared, reordered and misspelt words, so that the
# asymmetry of Monge-Elkan shows; string_hamming needs one length.
FAMILY_DATA["text"] = ["john smith", "smith john", "jon smyth", "mary smith",
                       "john a smith", "the john smith company"]
NAME_DATA["string_hamming"] = ["karolin", "kathrin", "kerstin", "karolyn", "carolin",
                               "caroler"]
SEQUENCE_FAMILIES.add("text")
NEW_SIMILARITIES.update({"levenshtein_similarity", "ngram_jaccard", "ngram_cosine",
                         "monge_elkan"})
# -- text: end --

# -- timeseries: begin --
# Univariate series of different lengths, compared as sequences.
FAMILY_DATA["timeseries"] = [
    np.array([0.0, 1.0, 2.0, 1.0, 0.0]),
    np.array([0.0, 0.5, 1.5, 2.0, 1.0, 0.5, 0.0]),
    np.array([1.0, 1.0, 1.0]),
    np.array([0.2, 1.1, 2.3, 0.9]),
    np.array([3.0, 2.0, 1.0, 0.0, -1.0, -2.0]),
    np.array([0.0, 2.0, 0.0, 2.0, 0.0, 2.0]),
]
SEQUENCE_FAMILIES.add("timeseries")
FAMILY_KWARGS["lcss"] = {"epsilon": 0.4}
# -- timeseries: end --

# -- geographic: begin --
# (latitude, longitude) in degrees: Paris, London, New York, Tokyo, Sydney, Rabat.
FAMILY_DATA["geographic"] = np.array([[48.8566, 2.3522], [51.5074, -0.1278],
                                      [40.7128, -74.0060], [35.6762, 139.6503],
                                      [-33.8688, 151.2093], [34.0209, -6.8416]])
# -- geographic: end --

SEQUENCE_METRICS = sorted(n for n, f in FAMILY.items()
                          if f in SEQUENCE_FAMILIES and n not in FITTED_NAMES) + ["ncd"]
ARRAY_METRICS = sorted(n for n, f in FAMILY.items()
                       if f not in SEQUENCE_FAMILIES | {"learned"}
                       and n != "ncd" and n not in FITTED_NAMES)
LEARNED = sorted(n for n, f in FAMILY.items() if f == "learned")


def _data(name):
    family = FAMILY[name]
    if name in NAME_DATA:
        return NAME_DATA[name]
    if family in FAMILY_DATA:
        return FAMILY_DATA[family]
    if family == "binary":
        return BINARY
    if family == "categorical":
        return CATEGORICAL
    if family == "distribution":
        return DISTRIBUTION
    if name in INFORMATION_ARRAYS:
        return VARIABLES
    if name == "tree_edit":
        return TREES
    if name == "graph_edit":
        return GRAPHS
    if name in SEQUENCE_METRICS:
        return STRINGS
    return POSITIVE if name in POSITIVE_ONLY else NUMERIC


def _kwargs(name):
    """Dataset-level parameters, fixed so that every mode sees the same ones.

    Without them the eight categorical measures that weigh values by their
    frequency take the frequencies from whatever they were given, which is a
    different sample in each mode; likewise the variances of seuclidean and the
    covariance of mahalanobis.
    """
    if name == "eskin":
        return {"m_k": get_attribute_distinct_counts(CATEGORICAL)}
    if name in {"gambaryan", "lin", "lin_normalized"}:
        return {"prob_dicts": compute_attribute_probabilities(CATEGORICAL)}
    if name in {"goodall", "iof", "of", "smirnov"}:
        return {"freq_dicts": compute_attribute_frequencies(CATEGORICAL)}
    if name == "mahalanobis":
        return {"cov": np.cov(NUMERIC, rowvar=False)}
    if name == "seuclidean":
        return {"V": np.var(NUMERIC, axis=0)}
    if name == "minkowski":
        return {"p": 3}
    return FAMILY_KWARGS.get(name, {})


def _d(name, *args, **extra):
    with warnings.catch_warnings():
        # Some binary measures are undefined for a pair of all-zero rows and
        # say so; the value (NaN) is still compared.
        warnings.simplefilter("ignore")
        return get_distance(name, *args, **_kwargs(name), **extra)


def _close(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=float),
                               np.asarray(expected, dtype=float),
                               rtol=1e-10, atol=1e-12, equal_nan=True)


def test_the_sweep_covers_the_registry():
    """Guard the guard: every registered name is in exactly one group."""
    groups = [set(ARRAY_METRICS), set(SEQUENCE_METRICS), set(LEARNED), FITTED_NAMES]
    assert set().union(*groups) == set(DISTANCE_REGISTRY)
    assert sum(map(len, groups)) == len(DISTANCE_REGISTRY)
    # The first eight families: a family that changes group shows up here.
    old = {n for n, f in FAMILY.items() if f in {
        "numeric", "angular", "binary", "categorical", "distribution",
        "information", "structure", "learned"}}
    assert len(set(ARRAY_METRICS) & old) == 58 and len(set(SEQUENCE_METRICS) & old) == 11


@pytest.mark.parametrize("name", ARRAY_METRICS)
class TestArrayMetricModesAgree:

    def test_point_to_array_is_a_row_of_point_to_point_calls(self, name):
        X = _data(name)
        Y = X[::-1]
        _close(_d(name, X[0], Y), [_d(name, X[0], y) for y in Y])

    def test_array_to_point_is_a_column_of_point_to_point_calls(self, name):
        X = _data(name)
        Y = X[::-1]
        _close(_d(name, X, Y[0]), [_d(name, x, Y[0]) for x in X])

    def test_array_to_array_is_a_loop_over_row_pairs(self, name):
        X = _data(name)
        Y = X[::-1]
        _close(_d(name, X, Y), [_d(name, x, y) for x, y in zip(X, Y)])

    def test_pairwise_is_the_matrix_of_point_to_point_calls(self, name):
        X = _data(name)
        result = _d(name, X)
        assert np.shape(result) == (len(X), len(X))
        _close(result, [[_d(name, a, b) for b in X] for a in X])

    def test_axis_one_compares_columns(self, name):
        X = _data(name)
        Y = X[::-1]
        _close(_d(name, X.T, Y.T, axis=1), _d(name, X, Y))
        _close(_d(name, X.T, axis=1), _d(name, X))


@pytest.mark.parametrize("name", SEQUENCE_METRICS)
def test_sequence_metric_pairwise_is_the_matrix_of_point_to_point_calls(name):
    items = _data(name)
    result = _d(name, items)
    assert np.shape(result) == (len(items), len(items))
    _close(result, [[_d(name, a, b) for b in items] for a in items])


# --- Identity of indiscernibles --------------------------------------------

# Measures where larger means more alike: the value at identity is a maximum
# (1 for the normalised ones, data-dependent for the rest), not 0.
SIMILARITIES = (
    {n for n, f in FAMILY.items() if f in {"binary", "categorical"}} - {"hamming"}
) | {"cosine", "inner_product", "pearson", "mutual_information", "joint_entropy",
     "jaro", "jaro_winkler", "smith_waterman"} | NEW_SIMILARITIES
# Pairs that differ only by scale are at distance 0 for a measure of angle, and
# the two Vicis measures are pseudo-distances; the distinct pair below is not
# one of those.
DISTANCES = sorted(set(ARRAY_METRICS + SEQUENCE_METRICS) - SIMILARITIES)
# Bhattacharyya at identity is -ln(sum(p)), and a sum of floats that should be
# 1 is 1 only to rounding: the value is 0 to within a few ulps, not exactly.
ROUNDING_AT_IDENTITY = {"bhattacharyya"}


def _is_zero(name, value):
    if name in ROUNDING_AT_IDENTITY:
        return np.all(np.abs(value) <= 4 * np.finfo(float).eps)
    return np.all(np.asarray(value) == 0.0)


@pytest.mark.parametrize("name", DISTANCES)
def test_a_distance_is_zero_at_identity_and_positive_elsewhere(name):
    data = _data(name)
    a, b = data[1], data[2]
    assert _is_zero(name, _d(name, a, a))
    assert _is_zero(name, _d(name, b, b))
    assert _d(name, a, b) > 0.0
    assert _is_zero(name, np.diag(np.asarray(_d(name, data), dtype=float)))


@pytest.mark.parametrize("name", sorted(SIMILARITIES))
def test_a_similarity_separates_distinct_objects(name):
    data = _data(name)
    a, b = data[1], data[2]
    assert not np.array_equal(a, b)
    assert _d(name, a, a) != _d(name, a, b)


def test_graph_edit_tells_apart_the_graphs_of_the_bug_report():
    """The LSAP assignment cost alone is 0 for these different graphs."""
    triangle = {"A": ["B", "C"], "B": ["A", "C"], "C": ["A", "B"]}
    path = {"A": ["B"], "B": ["A", "C"], "C": ["B"]}
    assert get_distance("graph_edit", triangle, path) == 1.0
    assert get_distance("graph_edit", path, triangle) == 1.0
    assert get_distance("graph_edit", triangle, triangle) == 0.0


# --- Learned metrics --------------------------------------------------------

@pytest.fixture(scope="module")
def fitted():
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    X, y = X[::5], y[::5]
    models = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in LEARNED:
            kwargs = {"n_regions": 2, "random_state": 0} if name == "local" else {}
            models[name] = _load_distance_class(name)(**kwargs).fit(X, y)
    return models, X


@pytest.mark.parametrize("name", LEARNED)
def test_learned_metric_modes_agree(fitted, name):
    models, X = fitted
    model, X = models[name], X[:8]
    Y = X[::-1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _close(model.compute(X[0], Y), [model.compute(X[0], y) for y in Y])
        _close(model.compute(X, Y), [model.compute(x, y) for x, y in zip(X, Y)])
        pairwise = model.compute(X)
        _close(pairwise, [[model.compute(a, b) for b in X] for a in X])
        assert np.all(np.diag(pairwise) == 0.0)
        assert model.compute(X[0], X[0]) == 0.0
        assert model.compute(X[0], X[5]) > 0.0
