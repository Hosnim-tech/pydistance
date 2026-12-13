# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""The mixed-data measures: Gower, HEOM and HVDM.

Each is checked against a direct transcription of its published definition,
written here one pair and one feature at a time, on random records with every
kind of feature and missing values; then the reading of tables (DataFrames
and their dtypes, object arrays, lists, iterators), the errors, and
cross_distance and nearest on tables.
"""

import collections
import math
import sys
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

from distmeasures import get_distance
from distmeasures.cross import cross_distance, dataset_statistics, nearest, pairwise_distance
from distmeasures.mixed import (
    HVDMDistance,
    gower_distance,
    heom_distance,
    hvdm_distance,
)
from distmeasures.mixed import _mixed
from distmeasures.utils import tables

pd = pytest.importorskip("pandas")

KINDS = ["numeric", "ordinal", "categorical", "binary", "numeric"]


def _missing(value):
    return value is None or (isinstance(value, float) and math.isnan(value))


def _records(n, seed, missing=0.15):
    """n records of KINDS, each value missing with the given probability."""
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        row = [float(np.round(rng.normal(50, 15), 2)), int(rng.integers(0, 4)),
               str(rng.choice(["red", "green", "blue"])), int(rng.integers(0, 2)),
               float(np.round(rng.exponential(3), 3))]
        rows.append([None if rng.random() < missing else v for v in row])
    return np.array(rows, dtype=object)


def _ranges(table, kinds):
    out = []
    for k, kind in enumerate(kinds):
        values = [v for v in table[:, k] if not _missing(v)]
        out.append(max(values) - min(values) if kind in ("numeric", "ordinal") else np.nan)
    return np.array(out, dtype=float)


def gower_reference(x, y, kinds, ranges, weights=None):
    """Gower (1971), one feature at a time."""
    weights = [1.0] * len(kinds) if weights is None else weights
    scored = weight = 0.0
    for a, b, kind, r, w in zip(x, y, kinds, ranges, weights):
        if _missing(a) or _missing(b) or (kind == "binary" and a == 0 and b == 0):
            continue
        if kind in ("numeric", "ordinal"):
            s = min(abs(a - b) / r, 1.0) if r > 0 else float(a != b)
        else:
            s = float(a != b)
        scored += w * s
        weight += w
    return scored / weight if weight > 0 else np.nan


def heom_reference(x, y, kinds, ranges):
    """Wilson and Martinez (1997), eq. 13 to 16."""
    total = 0.0
    for a, b, kind, r in zip(x, y, kinds, ranges):
        if _missing(a) or _missing(b):
            d = 1.0
        elif kind in ("numeric", "ordinal"):
            d = min(abs(a - b) / r, 1.0) if r > 0 else float(a != b)
        else:
            d = float(a != b)
        total += d * d
    return math.sqrt(total)


def hvdm_reference(train, labels, kinds, x, y):
    """Wilson and Martinez (1997), eq. 18 to 22, with the normalised VDM N2."""
    classes = sorted(set(labels))
    total = 0.0
    for k, kind in enumerate(kinds):
        a, b = x[k], y[k]
        if _missing(a) or _missing(b):
            total += 1.0
            continue
        column = [row[k] for row in train]
        if kind in ("numeric", "ordinal"):
            sigma = np.std([v for v in column if not _missing(v)])
            d = abs(a - b) / (4 * sigma) if sigma > 0 else float(a != b)
            total += d * d
            continue

        def probabilities(value):
            n = sum(1 for v in column if v == value)
            return [sum(1 for v, c in zip(column, labels) if v == value and c == cls) / n
                    if n else 0.0 for cls in classes]

        total += sum((p - q) ** 2 for p, q in zip(probabilities(a), probabilities(b)))
    return math.sqrt(total)


def _quiet(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


# --- Against the definitions -------------------------------------------------

class TestGower:
    X = _records(12, 1)
    Y = _records(9, 2)

    def test_matches_the_definition_pair_by_pair(self):
        ranges = _ranges(np.vstack([self.X, self.Y]), KINDS)
        result = gower_distance(self.X, self.Y[0], feature_types=KINDS, ranges=ranges)
        expected = [gower_reference(x, self.Y[0], KINDS, ranges) for x in self.X]
        np.testing.assert_allclose(result, expected, rtol=1e-15, equal_nan=True)

    def test_pairwise_estimates_the_ranges_from_the_table(self):
        ranges = _ranges(self.X, KINDS)
        expected = [[gower_reference(a, b, KINDS, ranges) for b in self.X] for a in self.X]
        np.testing.assert_allclose(gower_distance(self.X, feature_types=KINDS), expected,
                                   rtol=1e-15, equal_nan=True)

    def test_weights(self):
        weights = [2.0, 0.5, 1.0, 0.0, 3.0]
        ranges = _ranges(self.X, KINDS)
        expected = [[gower_reference(a, b, KINDS, ranges, weights) for b in self.X] for a in self.X]
        np.testing.assert_allclose(gower_distance(self.X, feature_types=KINDS, weights=weights),
                                   expected, rtol=1e-15, equal_nan=True)

    def test_every_mode_gives_the_same_float(self):
        ranges = _ranges(np.vstack([self.X, self.Y]), KINDS)
        kw = {"feature_types": KINDS, "ranges": ranges}
        cells = np.array([[gower_distance(a, b, **kw) for b in self.Y] for a in self.X])
        np.testing.assert_array_equal(cross_distance("gower", self.X, self.Y, **kw), cells)
        for i, a in enumerate(self.X):
            np.testing.assert_array_equal(gower_distance(a, self.Y, **kw), cells[i])
        np.testing.assert_array_equal(gower_distance(self.X[:9], self.Y, **kw),
                                      np.diag(cells[:9]))
        np.testing.assert_array_equal(gower_distance(self.X[:9].T, self.Y.T, axis=1, **kw),
                                      np.diag(cells[:9]))
        np.testing.assert_array_equal(gower_distance(self.X, self.Y[0], **kw), cells[:, 0])

    def test_a_hand_computed_pair(self):
        # age 30 vs 40 over a range of 20: 0.5; red vs blue: 1; 1 vs 0: 1.
        assert gower_distance([30, "red", 1], [40, "blue", 0],
                              feature_types=["numeric", "categorical", "binary"],
                              ranges=[20, np.nan, np.nan]) == pytest.approx(2.5 / 3)

    def test_two_zeros_of_a_binary_feature_are_left_out(self):
        types = ["binary", "binary", "categorical"]
        assert gower_distance([0, 1, "a"], [0, 0, "a"], feature_types=types) == 0.5
        # Two 0s of a categorical feature are a match.
        assert gower_distance([0, 1, "a"], [0, 0, "a"],
                              feature_types=["categorical"] * 3) == pytest.approx(1 / 3)

    def test_a_difference_wider_than_the_range_scores_one(self):
        assert gower_distance([0.0], [50.0], feature_types="numeric", ranges=[10.0]) == 1.0

    def test_a_constant_feature_scores_zero_if_equal_and_one_if_not(self):
        assert gower_distance([3.0, "a"], [3.0, "b"], feature_types=["numeric", "categorical"],
                              ranges=[0.0, np.nan]) == 0.5
        assert gower_distance([3.0, "a"], [4.0, "a"], feature_types=["numeric", "categorical"],
                              ranges=[0.0, np.nan]) == 0.5

    def test_nothing_to_compare_is_nan(self):
        assert np.isnan(gower_distance([None, 0], [1.0, 0], feature_types=["numeric", "binary"],
                                       ranges=[1.0, np.nan]))

    def test_identical_records_are_at_zero_despite_missing_values(self):
        record = [None, 2, "red", 1, 0.5]
        assert gower_distance(record, record, feature_types=KINDS, ranges=[1.0] * 5) == 0.0

    def test_two_records_alone_warn_that_their_ranges_are_their_own(self):
        with pytest.warns(UserWarning, match="estimated from the two records alone"):
            assert gower_distance([1.0, "a"], [3.0, "a"],
                                  feature_types=["numeric", "categorical"]) == 0.5
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gower_distance(["a"], ["b"], feature_types="categorical")

    def test_the_statistics_are_the_ranges(self):
        stats = dataset_statistics("gower", self.X, self.Y, feature_types=KINDS)
        np.testing.assert_array_equal(stats["ranges"], _ranges(np.vstack([self.X, self.Y]), KINDS))

    @pytest.mark.parametrize("weights, message", [
        ([1.0, 2.0], "one value per feature"),
        ([1.0, -1.0, 1.0, 1.0, 1.0], "finite and >= 0"),
        ([0.0] * 5, "not all 0"),
        ([1.0, np.inf, 1.0, 1.0, 1.0], "finite"),
    ])
    def test_invalid_weights(self, weights, message):
        with pytest.raises(ValueError, match=message):
            gower_distance(self.X, feature_types=KINDS, weights=weights)

    @pytest.mark.parametrize("ranges, message", [
        ([1.0, 2.0], "one value per feature"),
        ([-1.0, 1.0, np.nan, np.nan, 1.0], "finite and >= 0"),
        ([np.nan, 1.0, np.nan, np.nan, 1.0], "finite and >= 0"),
    ])
    def test_invalid_ranges(self, ranges, message):
        with pytest.raises(ValueError, match=message):
            gower_distance(self.X, feature_types=KINDS, ranges=ranges)
        with pytest.raises(ValueError, match=message):
            cross_distance("gower", self.X, self.Y, feature_types=KINDS, ranges=ranges)


class TestHEOM:
    X = _records(10, 3)

    def test_matches_the_definition_pair_by_pair(self):
        ranges = _ranges(self.X, KINDS)
        expected = [[heom_reference(a, b, KINDS, ranges) for b in self.X] for a in self.X]
        np.testing.assert_allclose(heom_distance(self.X, feature_types=KINDS), expected,
                                   rtol=1e-15)

    def test_a_missing_value_counts_one_even_against_itself(self):
        record = [None, 2, "red", None, 0.5]
        assert heom_distance(record, record, feature_types=KINDS,
                             ranges=[1.0] * 5) == pytest.approx(math.sqrt(2))

    def test_binary_features_are_compared_as_categories(self):
        assert heom_distance([0, 0], [0, 1], feature_types="binary") == 1.0

    def test_every_mode_gives_the_same_float(self):
        Y = _records(10, 4)
        kw = {"feature_types": KINDS, "ranges": _ranges(np.vstack([self.X, Y]), KINDS)}
        cells = np.array([[heom_distance(a, b, **kw) for b in Y] for a in self.X])
        np.testing.assert_array_equal(cross_distance("heom", self.X, Y, **kw), cells)
        np.testing.assert_array_equal(heom_distance(self.X, Y, **kw), np.diag(cells))
        np.testing.assert_array_equal(heom_distance(self.X[2], Y, **kw), cells[2])
        np.testing.assert_array_equal(cross_distance("heom", self.X, Y, feature_types=KINDS),
                                      cells)


TRAIN = _records(40, 5)
LABELS = np.random.default_rng(6).choice(["a", "b", "c"], 40)


@pytest.fixture(scope="module")
def model():
    return HVDMDistance().fit(TRAIN, LABELS, feature_types=KINDS)


class TestHVDM:

    def test_matches_the_definition_pair_by_pair(self, model):
        test = _records(8, 7)
        expected = [[hvdm_reference(TRAIN, list(LABELS), KINDS, a, b) for b in test]
                    for a in test]
        np.testing.assert_allclose(model.compute(test), expected, rtol=1e-13)

    def test_every_mode_gives_the_same_float(self, model):
        X, Y = _records(7, 8), _records(7, 9)
        cells = np.array([[model.compute(a, b) for b in Y] for a in X])
        np.testing.assert_array_equal(cross_distance(model, X, Y), cells)
        np.testing.assert_array_equal(model.compute(X, Y), np.diag(cells))
        np.testing.assert_array_equal(model.compute(X[3], Y), cells[3])
        np.testing.assert_array_equal(model.compute(X.T, Y.T, axis=1), np.diag(cells))
        np.testing.assert_array_equal(hvdm_distance(X[0], Y[0], fitted_hvdm=model), cells[0, 0])

    def test_categories_with_the_same_classes_are_at_zero(self):
        train = [["red", 1.0], ["red", 2.0], ["blue", 3.0], ["green", 4.0]]
        model = HVDMDistance().fit(train, [0, 0, 1, 1], feature_types=["categorical", "numeric"])
        assert model.compute(["blue", 1.0], ["green", 1.0]) == 0.0
        assert model.compute(["red", 1.0], ["blue", 1.0]) == pytest.approx(math.sqrt(2))
        # An unseen category has no class probabilities.
        assert model.compute(["purple", 1.0], ["red", 1.0]) == 1.0
        np.testing.assert_array_equal(model.classes_, [0, 1])

    def test_a_constant_numeric_feature(self):
        model = HVDMDistance().fit([[1.0, "a"], [1.0, "b"]], [0, 1],
                                   feature_types=["numeric", "categorical"])
        assert model.compute([1.0, "a"], [2.0, "a"]) == 1.0
        assert model.compute([1.0, "a"], [1.0, "a"]) == 0.0

    def test_a_numeric_feature_never_observed(self):
        model = HVDMDistance().fit([[None, "a"], [None, "b"]], [0, 1],
                                   feature_types=["numeric", "categorical"])
        assert model.compute([1.0, "a"], [1.0, "a"]) == 0.0

    def test_must_be_fitted(self):
        with pytest.raises(RuntimeError, match="not fitted"):
            HVDMDistance().compute([1.0], [2.0])
        with pytest.raises(RuntimeError, match="not fitted"):
            cross_distance(HVDMDistance(), [[1.0]], [[2.0]])
        with pytest.raises(ValueError, match="fitted model"):
            hvdm_distance([1.0], [2.0])

    @pytest.mark.parametrize("X, y, message", [
        ([1.0, 2.0], [0, 1], "a table of records"),
        (np.empty((0, 2), dtype=object), [], "a table of records"),
        ([[1.0], [2.0]], [0, 1, 1], "one label per record"),
    ])
    def test_fit_needs_a_labelled_table(self, X, y, message):
        with pytest.raises(ValueError, match=message):
            HVDMDistance().fit(X, y, feature_types="numeric")

    def test_records_need_the_fitted_features(self, model):
        with pytest.raises(ValueError, match="fitted on 5 features"):
            model.compute([1.0, 2.0], [1.0, 2.0])

    def test_a_dataframe_is_put_in_the_fitted_column_order(self):
        frame = pd.DataFrame({"colour": ["red", "red", "blue", "green"],
                              "size": [1.0, 2.0, 3.0, 4.0]})
        model = HVDMDistance().fit(frame, [0, 0, 1, 1])
        reordered = frame[["size", "colour"]]
        np.testing.assert_array_equal(model.compute(reordered), model.compute(frame))
        assert model.feature_types_ == ["categorical", "numeric"]


# --- Reading tables ----------------------------------------------------------

class TestDataFrames:
    FRAME = pd.DataFrame({
        "age": [25.0, 40.0, None, 33.0],
        "job": ["nurse", "engineer", "nurse", None],
        "size": pd.Categorical(["S", "L", "M", "M"], categories=["S", "M", "L"], ordered=True),
        "smoker": [True, False, False, True],
        "visits": pd.array([3, None, 1, 2], dtype="Int64"),
    })
    # The same records as numbers: ranks for the ordered sizes.
    ARRAY = np.array([[25.0, "nurse", 0, True, 3], [40.0, "engineer", 2, False, None],
                      [None, "nurse", 1, False, 1], [33.0, None, 1, True, 2]], dtype=object)
    TYPES = ["numeric", "categorical", "ordinal", "categorical", "numeric"]

    def test_the_kinds_come_from_the_dtypes(self):
        assert tables.dtype_feature_types(self.FRAME) == self.TYPES
        np.testing.assert_array_equal(gower_distance(self.FRAME),
                                      gower_distance(self.ARRAY, feature_types=self.TYPES))
        np.testing.assert_array_equal(heom_distance(self.FRAME),
                                      heom_distance(self.ARRAY, feature_types=self.TYPES))

    def test_a_dict_overrides_some_columns(self):
        as_binary = gower_distance(self.FRAME, feature_types={"smoker": "binary"})
        types = self.TYPES[:3] + ["binary"] + self.TYPES[4:]
        np.testing.assert_array_equal(as_binary, gower_distance(self.ARRAY, feature_types=types))
        with pytest.raises(ValueError, match="not a column"):
            gower_distance(self.FRAME, feature_types={"height": "numeric"})

    def test_a_series_is_one_record(self):
        row = self.FRAME.iloc[1]
        np.testing.assert_array_equal(gower_distance(row, self.FRAME),
                                      gower_distance(self.FRAME)[1])

    def test_columns_are_matched_by_name(self):
        shuffled = self.FRAME[["smoker", "age", "visits", "size", "job"]]
        np.testing.assert_array_equal(gower_distance(self.FRAME, shuffled),
                                      gower_distance(self.FRAME, self.FRAME))
        with pytest.raises(ValueError, match="different columns"):
            gower_distance(self.FRAME, self.FRAME.rename(columns={"age": "years"}))

    def test_cross_distance_and_nearest(self):
        train, test = self.FRAME.iloc[:3], self.FRAME.iloc[3:]
        stats = dataset_statistics("gower", train)
        cells = cross_distance("gower", test, train, **stats)
        np.testing.assert_array_equal(cells[0], gower_distance(test.iloc[0], train, **stats))
        index, values = nearest("gower", test.iloc[0], train, k=2, **stats)
        np.testing.assert_array_equal(values, np.sort(cells[0])[:2])
        np.testing.assert_array_equal(index, np.argsort(cells[0], kind="stable")[:2])
        batch_index, _ = nearest("gower", test, train, k=1, batch=True, **stats)
        assert batch_index.shape == (1, 1)

    def test_ordered_categories_must_agree(self):
        other = self.FRAME.copy()
        other["size"] = pd.Categorical(["S", "L", "M", "M"], categories=["L", "M", "S"],
                                       ordered=True)
        with pytest.raises(ValueError, match="different ordered categories"):
            gower_distance(self.FRAME, other)

    def test_a_value_outside_the_ordered_categories(self):
        types = ["ordinal"]
        model = HVDMDistance().fit(pd.DataFrame({"size": pd.Categorical(
            ["S", "M"], categories=["S", "M"], ordered=True)}), [0, 1], feature_types=types)
        with pytest.raises(ValueError, match="not one of its categories"):
            model.compute(["XL"], ["S"])

    def test_dates_are_refused(self):
        frame = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-02-01"])})
        with pytest.raises(TypeError, match="dates or durations"):
            gower_distance(frame)

    def test_axis_one_does_not_apply(self):
        with pytest.raises(ValueError, match="axis=1 does not apply"):
            gower_distance(self.FRAME, axis=1)


class TestRecords:
    X = _records(5, 10, missing=0.0)

    @pytest.mark.parametrize("make", [iter, lambda v: (e for e in v), collections.deque, tuple])
    def test_any_iterable_of_values_is_a_record(self, make):
        x, y = self.X[0].tolist(), self.X[1].tolist()
        kw = {"feature_types": KINDS, "ranges": [1.0] * 5}
        assert gower_distance(make(x), make(y), **kw) == gower_distance(x, y, **kw)

    def test_a_list_of_records(self):
        np.testing.assert_array_equal(gower_distance(self.X.tolist(), feature_types=KINDS),
                                      gower_distance(self.X, feature_types=KINDS))

    def test_the_kinds_are_needed_without_a_dataframe(self):
        with pytest.raises(ValueError, match="gower_categorical"):
            gower_distance(self.X)

    @pytest.mark.parametrize("types, message", [
        (["numeric"], "1 entries for 5 features"),
        (["numeric", "ordinal", "nominal", "binary", "numeric"], "Unknown feature type"),
    ])
    def test_invalid_kinds(self, types, message):
        with pytest.raises(ValueError, match=message):
            gower_distance(self.X, feature_types=types)

    def test_values_that_do_not_fit_their_kind(self):
        with pytest.raises(ValueError, match="Feature 2 is numeric, but holds 'red'"):
            gower_distance(self.X, feature_types="numeric")
        with pytest.raises(ValueError, match="binary, but holds values other than 0 and 1"):
            gower_distance([[2], [0]], feature_types="binary")

    def test_text_numbers_are_read_as_numbers(self):
        assert gower_distance(["1.5"], ["2.5"], feature_types="numeric", ranges=[2.0]) == 0.5

    @pytest.mark.parametrize("bad, error, message", [
        ("abc", TypeError, "not a single string"),
        (np.zeros((2, 2, 2)), ValueError, "3 dimensions"),
        (sp.csr_matrix(np.eye(2)), TypeError, "Sparse matrices are not supported"),
    ])
    def test_inputs_that_are_not_records(self, bad, error, message):
        with pytest.raises(error, match=message):
            gower_distance(bad, feature_types="numeric")

    def test_records_of_different_lengths(self):
        with pytest.raises(ValueError, match="different numbers of features"):
            gower_distance([1.0, 2.0], [1.0], feature_types="numeric")

    def test_empty_input_is_nan_with_a_warning(self):
        with pytest.warns(UserWarning):
            assert np.isnan(gower_distance(np.empty((0, 2), dtype=object), feature_types="numeric"))

    def test_more_rows_than_one_block(self, monkeypatch):
        monkeypatch.setattr(_mixed, "BLOCK", 4)
        X = _records(11, 11)
        expected = np.array([[gower_distance(a, b, feature_types=KINDS, ranges=[1.0] * 5)
                              for b in X] for a in X])
        np.testing.assert_array_equal(
            gower_distance(X, feature_types=KINDS, ranges=[1.0] * 5), expected)

    def test_pairwise_in_parallel(self):
        X = _records(8, 12)
        np.testing.assert_array_equal(pairwise_distance("heom", X, n_jobs=2, feature_types=KINDS),
                                      heom_distance(X, feature_types=KINDS))

    def test_a_categorical_feature_shares_one_vocabulary(self):
        # "b" is code 1 of x's vocabulary and code 0 of y's alone.
        assert get_distance("gower", [["a"], ["b"]], [["b"], ["b"]],
                            feature_types="categorical").tolist() == [1.0, 0.0]


class TestTableHelpers:
    def test_missing_values(self):
        for value in (None, np.nan, np.float32("nan"), pd.NA, pd.NaT):
            assert tables.is_missing(value)
        for value in (0, "", "nan", [1, 2], 1.5):
            assert not tables.is_missing(value)

    def test_without_pandas_loaded(self, monkeypatch):
        monkeypatch.delitem(sys.modules, "pandas")
        assert tables.pandas_kind([1, 2]) is None
        assert not tables.is_missing("x")
        assert tables.is_missing(None)

    def test_durations_are_refused_too(self):
        frame = pd.DataFrame({"wait": pd.to_timedelta([1, 2], unit="D")})
        with pytest.raises(TypeError, match="dates or durations"):
            tables.dtype_feature_types(frame)

    def test_unordered_categoricals_are_categories(self):
        frame = pd.DataFrame({"c": pd.Categorical(["a", "b"])})
        assert tables.dtype_feature_types(frame) == ["categorical"]
        assert tables.ordered_categories(frame) == {}

    def test_aligned(self):
        table = np.array([[1, 2]], dtype=object)
        assert tables.aligned(table, ["a", "b"], None) is table
        np.testing.assert_array_equal(tables.aligned(table, ["b", "a"], ["a", "b"]), [[2, 1]])
