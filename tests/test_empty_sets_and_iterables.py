# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Checks for two defects found in review.

1. Binary measures handled 0/0 in four different ways. The rule: a measure
   that compares the 1s treats two all-zero vectors as identical empty sets
   and returns its value at identity; an association coefficient returns NaN
   where its formula is 0/0, which happens only for a constant vector.
2. range objects, generators and other iterables were rejected.
"""

import array
import collections
import warnings

import numpy as np
import pytest

from distmeasures import get_distance
from test_mode_agreement import ARRAY_METRICS, _d, _data

ZERO = [0, 0, 0, 0]
ONES = [1, 1, 1, 1]
MIXED = [1, 0, 1, 0]

# Measures that compare the 1s (Ochiai II compares the 1s and the 0s alike):
# value for two all-zero vectors, and for an all-zero vector against MIXED.
OVERLAP = {
    "jaccard": (1.0, 0.0), "dice": (1.0, 0.0), "ochiai_i": (1.0, 0.0),
    "sokal_sneath_i": (1.0, 0.0), "mountford": (1.0, 0.0),
    "baroni_urbani_i": (1.0, 0.0), "baroni_urbani_ii": (1.0, -1.0),
    "ochiai_ii": (1.0, 0.0),
}
ASSOCIATION = ["cole", "yule_q", "yule_w", "goodman_kruskal"]


def _all_modes(name, x, y):
    """The value for (x, y) from every computation mode, which must agree."""
    X, Y = np.array([x, MIXED]), np.array([y, MIXED])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return [get_distance(name, x, y),
                get_distance(name, x, Y)[0],
                get_distance(name, X, Y)[0],
                get_distance(name, np.array([x, y]))[0, 1]]


class TestZeroOverZeroRule:
    @pytest.mark.parametrize("name", sorted(OVERLAP))
    def test_two_empty_sets_are_identical(self, name):
        at_identity, _ = OVERLAP[name]
        assert _all_modes(name, ZERO, ZERO) == [at_identity] * 4
        assert get_distance(name, np.array(ZERO))[0, 0] == at_identity

    @pytest.mark.parametrize("name", sorted(OVERLAP))
    def test_an_empty_set_shares_nothing_with_another(self, name):
        _, no_overlap = OVERLAP[name]
        assert _all_modes(name, ZERO, MIXED) == [no_overlap] * 4

    @pytest.mark.parametrize("name", ASSOCIATION)
    @pytest.mark.parametrize("x,y", [(ZERO, ZERO), (ONES, ONES), (ZERO, ONES)])
    def test_two_constant_vectors_have_no_association(self, name, x, y):
        assert np.isnan(_all_modes(name, x, y)).all()

    @pytest.mark.parametrize("name", ["cole", "yule_q", "yule_w"])
    def test_one_constant_vector_is_enough_for_a_0_over_0(self, name):
        assert np.isnan(_all_modes(name, ZERO, MIXED)).all()
        assert np.isnan(_all_modes(name, ONES, MIXED)).all()

    def test_ochiai_ii_reads_the_0s_as_it_reads_the_1s(self):
        """Ochiai on the 1s times Ochiai on the 0s, each read as sets."""
        assert _all_modes("ochiai_ii", ONES, ONES) == [1.0] * 4
        assert _all_modes("ochiai_ii", ONES, MIXED) == [0.0] * 4
        assert _all_modes("ochiai_ii", ZERO, ONES) == [0.0] * 4

    def test_goodman_kruskal_is_defined_with_one_constant_vector(self):
        """lambda = 0 here: knowing a constant vector predicts nothing."""
        assert _all_modes("goodman_kruskal", ZERO, MIXED) == [0.0] * 4

    @pytest.mark.parametrize("name", ASSOCIATION)
    def test_varying_vectors_still_give_the_extremes(self, name):
        assert get_distance(name, MIXED, MIXED) == 1.0
        opposite = get_distance(name, MIXED, [0, 1, 0, 1])
        assert opposite == (1.0 if name == "goodman_kruskal" else -1.0)

    def test_empty_input_is_still_nan(self):
        with pytest.warns(UserWarning):
            assert np.isnan(get_distance("sokal_sneath_i", [], []))


class TestIterableInputs:
    def test_the_reported_call(self):
        assert get_distance("euclidean", range(3), range(1, 4)) == pytest.approx(3 ** 0.5)

    @pytest.mark.parametrize("make", [
        iter, lambda v: (e for e in v), lambda v: map(float, v),
        collections.deque, lambda v: array.array("d", v)])
    def test_every_array_metric_reads_them_like_a_list(self, make):
        for name in ARRAY_METRICS:
            X = _data(name)
            if X.dtype == object:
                continue  # records holding text: test_mixed.py reads them from iterables
            x, y = X[0].tolist(), X[1].tolist()
            np.testing.assert_allclose(_d(name, make(x), make(y)), _d(name, x, y),
                                       equal_nan=True, err_msg=name)

    def test_an_iterator_is_read_once_in_every_mode(self):
        """seuclidean and mahalanobis used to normalise y three times."""
        X = np.random.default_rng(0).normal(size=(5, 3))
        for name, kw in [("seuclidean", {"V": X.var(axis=0)}),
                         ("mahalanobis", {"cov": np.cov(X, rowvar=False)})]:
            expected = get_distance(name, X[0], X[1], **kw)
            assert get_distance(name, iter(X[0]), iter(X[1]), **kw) == expected
            np.testing.assert_allclose(
                get_distance(name, iter(X[0]), iter(X), **kw),
                get_distance(name, X[0], X, **kw))

    def test_learned_metrics_read_them_too(self):
        from distmeasures.learned import (KernelMahalanobisDistance, LMNNDistance,
                                          LocalAdaptiveMetricDistance, NCADistance,
                                          RCADistance)
        rng = np.random.default_rng(0)
        X, y = rng.normal(size=(30, 3)), np.repeat([0, 1, 2], 10)
        for cls in (RCADistance, NCADistance, LMNNDistance, KernelMahalanobisDistance,
                    LocalAdaptiveMetricDistance):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = cls(random_state=0).fit(X, y) if cls is LocalAdaptiveMetricDistance \
                    else cls().fit(X, y)
            expected = model.compute([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
            assert model.compute(range(3), range(1, 4)) == expected
            assert model.compute(iter([0.0, 1.0, 2.0]), (v for v in [1.0, 2.0, 3.0])) == expected

    def test_any_ordered_iterable(self):
        class Readings:
            def __iter__(self):
                return iter([0.0, 1.0, 2.0])
        assert get_distance("euclidean", {"a": 0, "b": 1, "c": 2}.values(), [1, 2, 3]) \
            == pytest.approx(3 ** 0.5)
        assert get_distance("euclidean", Readings(), [1, 2, 3]) == pytest.approx(3 ** 0.5)

    BAD = ["abc", b"abc", {1, 2, 3}, frozenset({1}), {"a": 1}, {"a": 1}.keys(),
           {"a": 1}.items(), iter({3, 1, 2}), object()]

    @pytest.mark.parametrize("bad", BAD)
    def test_text_unordered_or_non_iterable_inputs_are_rejected(self, bad):
        with pytest.raises(TypeError, match="Unsupported input type"):
            get_distance("euclidean", bad, [1, 2, 3])

    def test_learned_fit_and_transform_read_iterators(self):
        from distmeasures.learned import KernelMahalanobisDistance, RCADistance
        rng = np.random.default_rng(1)
        X, y = rng.normal(size=(30, 3)), np.repeat([0, 1, 2], 10)
        for cls in (RCADistance, KernelMahalanobisDistance):
            reference = cls().fit(X, y)
            model = cls().fit(iter(X.tolist()), iter(y.tolist()))
            np.testing.assert_allclose(model.transform(iter(X.tolist())), reference.transform(X))

    @pytest.mark.parametrize("bad", ["123", {1.0, 2.0, 3.0}, {"a": 1.0}])
    def test_learned_metrics_refuse_what_the_others_refuse(self, bad):
        from distmeasures.learned import RCADistance
        X, y = np.random.default_rng(2).normal(size=(30, 3)), np.repeat([0, 1, 2], 10)
        model = RCADistance().fit(X, y)
        with pytest.raises(TypeError, match="Unsupported input type"):
            model.compute(bad, [1.0, 2.0, 3.0])
