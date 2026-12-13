# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for the point-to-array callbacks and the defensive guards behind them.

Every metric with a chunked pairwise path exposes a ``_point_to_array_*_func``
callback, and each one opens by promoting a 1-D point to a row. The chunked
machinery never passes a 1-D point, so that promotion was dead in practice even
though the callbacks themselves are public enough to be handed to
``memory_efficient_pairwise`` directly. The sweep below calls each one both ways
and requires the same answer, which is what the promotion is for.

The guard tests that follow reach past dispatch on purpose, for the reason
``test_internal_guards`` sets out: a zero-attribute array has size 0, so
``_check_empty`` answers it before any metric method runs. Calling the method
directly is the only way to show the guard behaves as documented.
"""

import inspect
import re
import warnings

import numpy as np
import pytest

from distmeasures.registry import DISTANCE_REGISTRY, _load_distance_class
from distmeasures.utils.categorical_utils import (
    compute_attribute_frequencies,
    compute_attribute_probabilities,
    get_attribute_distinct_counts,
)

FAMILY = {
    name: str(spec[0] if isinstance(spec, (tuple, list)) else spec).split(".")[1]
    for name, spec in DISTANCE_REGISTRY.items()
}

ARRAYS = {
    "numeric": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [2.0, 1.0, 4.0]]),
    "angular": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [2.0, 1.0, 4.0]]),
    "binary": np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0]], dtype=bool),
    "categorical": np.array([[0, 1, 0], [1, 0, 1], [0, 0, 2]]),
    "distribution": np.array([[0.2, 0.3, 0.5], [0.1, 0.4, 0.5], [0.6, 0.2, 0.2]]),
}
POINTS = {
    "numeric": np.array([1.5, 2.5, 3.5]),
    "angular": np.array([1.5, 2.5, 3.5]),
    "binary": np.array([1, 1, 0], dtype=bool),
    "categorical": np.array([0, 0, 1]),
    "distribution": np.array([0.3, 0.3, 0.4]),
}


def _callbacks():
    """Every ``_point_to_array_*_func`` that promotes a 1-D point to a row."""
    found = []
    for name in sorted(DISTANCE_REGISTRY):
        if FAMILY[name] not in ARRAYS:
            continue
        cls = _load_distance_class(name)
        for attr in dir(cls):
            if not re.match(r"_point_to_array_\w*func$", attr):
                continue
            if "point[np.newaxis, :]" in inspect.getsource(getattr(cls, attr)):
                found.append((name, attr))
    return found


CALLBACKS = _callbacks()


def _extra_args(name, point, array):
    """Metric-specific arguments the callback needs beyond point and array."""
    if name == "eskin":
        return (get_attribute_distinct_counts(array),)
    if name in {"gambaryan", "lin", "lin_normalized"}:
        return (compute_attribute_probabilities(array),)
    if name in {"goodall", "iof", "of", "smirnov"}:
        return (compute_attribute_frequencies(array),)
    if name == "l1_log":
        return (1e-10,)
    if name == "minkowski":
        return (3.0,)
    return ()


class TestPointPromotionInCallbacks:
    """A 1-D point and the same point as a single row give the same answer."""

    @pytest.mark.parametrize(
        "name,attr", CALLBACKS, ids=[f"{n}.{a}" for n, a in CALLBACKS]
    )
    def test_one_dimensional_point_is_promoted(self, name, attr):
        family = FAMILY[name]
        array, point = ARRAYS[family], POINTS[family]
        metric = _load_distance_class(name)()
        # Two callbacks read state the pairwise path stashes on the instance
        # before handing them to the chunked helper; without it they refuse to
        # run at all, so the promotion below is what is under test, not the
        # covariance or variance estimate.
        if name == "mahalanobis":
            metric._current_cov_matrix = np.cov(ARRAYS["numeric"], rowvar=False) + np.eye(3)
        elif name == "seuclidean":
            metric._current_V = np.var(ARRAYS["numeric"], axis=0, ddof=1)
        callback = getattr(metric, attr)
        extra = _extra_args(name, point, array)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            flat = np.ravel(callback(point, array, *extra))
            as_row = np.ravel(callback(point[np.newaxis, :], array, *extra))

        assert flat.shape == (array.shape[0],), (
            f"{name}.{attr} returned {flat.shape} for {array.shape[0]} rows"
        )
        np.testing.assert_allclose(flat, as_row, rtol=1e-12, equal_nan=True)

    def test_the_sweep_reaches_every_family_that_has_callbacks(self):
        """A guard on the discovery above: a rename must not silently empty it."""
        assert len(CALLBACKS) >= 40
        families = {FAMILY[n] for n, _ in CALLBACKS}
        # Cosine, angular, Pearson and correlation have no callbacks: their
        # pairwise matrix is one product of normalised rows. Inner product
        # keeps one.
        assert families == {"numeric", "binary", "categorical", "distribution", "angular"}


class TestZeroAttributeGuards:
    """The per-method guards dispatch never lets run.

    Mountford, Sokal-Sneath III and Roger-Tanimoto keep their own guards rather
    than inheriting the shared one, and Mountford and Sokal-Sneath III were the
    two measures whose behaviour changed when an earlier pass tried to delete
    guards wholesale. They are pinned here so a second attempt cannot repeat it.
    """

    EMPTY_ARRAY = np.zeros((3, 0), dtype=bool)
    EMPTY_POINT = np.zeros(0, dtype=bool)

    @pytest.mark.parametrize("name", ["mountford", "sokal_sneath_iii"])
    def test_point_to_array_warns_and_returns_nan(self, name):
        metric = _load_distance_class(name)()
        with pytest.warns(UserWarning, match="zero attributes"):
            result = metric._compute_point_to_array(self.EMPTY_POINT, self.EMPTY_ARRAY)
        assert result.shape == (3,)
        assert np.all(np.isnan(result))

    @pytest.mark.parametrize("name", ["mountford", "sokal_sneath_iii"])
    def test_point_to_point_warns_and_returns_nan(self, name):
        metric = _load_distance_class(name)()
        with pytest.warns(UserWarning, match="zero attributes"):
            result = metric._compute_point_to_point(self.EMPTY_POINT, self.EMPTY_POINT)
        assert np.isnan(result)

    @pytest.mark.parametrize("name", ["mountford", "sokal_sneath_iii"])
    def test_array_to_array_warns_and_returns_nan(self, name):
        metric = _load_distance_class(name)()
        with pytest.warns(UserWarning, match="zero attributes"):
            result = metric._compute_array_to_array(self.EMPTY_ARRAY, self.EMPTY_ARRAY)
        assert result.shape == (3,)
        assert np.all(np.isnan(result))

    @pytest.mark.parametrize("name", ["cole", "yule_q", "yule_w"])
    def test_shared_pairwise_guard_warns_and_returns_nan(self, name):
        """The version inherited from BinaryContingencyBase.

        Only the measures that set ``zero_attribute_warning`` take it; the
        others leave the case to their formula, which is the point of the
        attribute being opt-in.
        """
        metric = _load_distance_class(name)()
        assert metric.zero_attribute_warning is not None
        with pytest.warns(UserWarning, match="zero attributes"):
            result = metric._compute_pairwise(self.EMPTY_ARRAY)
        assert result.shape == (3, 3)
        assert np.all(np.isnan(result))

    @pytest.mark.parametrize("name", ["goodman_kruskal", "ochiai_i", "ochiai_ii"])
    def test_measures_without_a_warning_fall_through_to_the_formula(self, name):
        metric = _load_distance_class(name)()
        assert metric.zero_attribute_warning is None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = metric._compute_pairwise(self.EMPTY_ARRAY)
        assert result.shape == (3, 3)

    def test_roger_tanimoto_pairwise_guard_warns_and_returns_nan(self):
        metric = _load_distance_class("roger_tanimoto")()
        with pytest.warns(UserWarning, match="zero attributes"):
            result = metric._compute_pairwise(self.EMPTY_ARRAY)
        assert result.shape == (3, 3)
        assert np.all(np.isnan(result))

    def test_roger_tanimoto_broadcasting_warns_on_a_partial_nan_matrix(self):
        """Warns only when some entries are NaN, not when all of them are."""
        metric = _load_distance_class("roger_tanimoto")()
        with pytest.warns(UserWarning, match="zero denominator"):
            result = metric._compute_pairwise_broadcasting(self.EMPTY_ARRAY)
        assert result.shape == (3, 3)
        assert np.all(np.diag(result) == 1.0)
        assert np.all(np.isnan(result[~np.eye(3, dtype=bool)]))

    def test_baroni_urbani_marks_empty_pairs_nan(self):
        """Both variants blank out rows whose contingency table is empty."""
        for name in ("baroni_urbani_i", "baroni_urbani_ii"):
            metric = _load_distance_class(name)()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = metric._compute_safe(
                    np.array([0, 1]), np.array([0, 1]),
                    np.array([0, 1]), np.array([0, 1]),
                )
            assert np.isnan(result[0]), f"{name} left an empty pair defined"
            assert not np.isnan(result[1])


class TestAbstractHooksRefuseToRun:
    """The base classes each declare a hook they leave to their subclasses."""

    def test_linear_metric_base_requires_fit(self):
        """Everything in LinearMetricBase follows from L, which only fit sets."""
        from distmeasures.learned._linear_base import LinearMetricBase

        with pytest.raises(NotImplementedError):
            LinearMetricBase.fit(object(), np.zeros((3, 2)), np.array([0, 1, 0]))

    def test_contingency_base_requires_compute_safe(self):
        from distmeasures.binary._contingency_base import BinaryContingencyBase

        counts = (np.array([1]), np.array([1]), np.array([1]), np.array([1]))
        with pytest.raises(NotImplementedError):
            BinaryContingencyBase._compute_safe(object(), *counts)

    def test_yule_base_requires_association_terms(self):
        from distmeasures.binary._yule_base import YuleCoefficientBase

        with pytest.raises(NotImplementedError):
            YuleCoefficientBase._association_terms(np.array([1.0]), np.array([1.0]))


class TestFrequencyDictTypeChecking:
    """The frequency-based categorical measures reject a non-mapping argument.

    Each takes a precomputed dict so a caller can share one across calls; a list
    or an array would index by position and silently score against the wrong
    attribute, so it is refused rather than coerced.
    """

    X = np.array([[0, 1], [1, 0], [0, 0]])
    POINT = np.array([0, 1])

    @pytest.mark.parametrize("name", ["iof", "of", "smirnov"])
    @pytest.mark.parametrize("bad", [[{0: 1}], np.array([1, 2]), "frequencies", 7])
    def test_freq_dicts_must_be_a_mapping(self, name, bad):
        metric = _load_distance_class(name)()
        with pytest.raises(TypeError):
            metric._compute_point_to_point(self.POINT, self.POINT, bad)
        with pytest.raises(TypeError):
            metric._compute_point_to_array(self.POINT, self.X, bad)

    @pytest.mark.parametrize("name", ["gambaryan", "goodall", "lin", "lin_normalized"])
    @pytest.mark.parametrize("bad", [[{0: 0.5}], np.array([0.5]), "probabilities"])
    def test_prob_dicts_must_be_a_mapping(self, name, bad):
        metric = _load_distance_class(name)()
        with pytest.raises(TypeError):
            metric._compute_point_to_point(self.POINT, self.POINT, bad)

    @pytest.mark.parametrize(
        "name", ["iof", "of", "smirnov", "gambaryan", "goodall", "lin", "lin_normalized"]
    )
    def test_the_point_to_array_route_checks_too(self, name):
        metric = _load_distance_class(name)()
        with pytest.raises(TypeError):
            metric._compute_point_to_array(self.POINT, self.X, ["not a mapping"])

    @pytest.mark.parametrize(
        "name", ["iof", "of", "smirnov", "gambaryan", "goodall", "lin", "lin_normalized"]
    )
    def test_the_array_to_array_route_checks_too(self, name):
        metric = _load_distance_class(name)()
        with pytest.raises(TypeError):
            metric._compute_array_to_array(self.X, self.X, ["not a mapping"])


class TestUnknownComputationMode:
    """The final else of each dispatcher.

    No input reaches it - get_computation_mode returns one of a fixed set - but
    it is the branch that would catch a new mode added without a handler, so it
    is worth showing that it raises rather than falling through to None.
    """

    @pytest.mark.parametrize(
        "module,attr",
        [
            ("distmeasures.base", "get_computation_mode"),
            ("distmeasures.numeric.mahalanobis", "get_computation_mode"),
            ("distmeasures.numeric.seuclidean", "get_computation_mode"),
            ("distmeasures.angular.correlation_distance", "get_computation_mode"),
            ("distmeasures.binary.hamming", "get_computation_mode"),
        ],
    )
    def test_an_unrecognised_mode_raises(self, monkeypatch, module, attr):
        import importlib

        mod = importlib.import_module(module)
        if not hasattr(mod, attr):
            pytest.skip(f"{module} does not resolve the mode itself")
        monkeypatch.setattr(mod, attr, lambda *a, **k: "no_such_mode")

        metric = {
            "distmeasures.base": "euclidean",
            "distmeasures.numeric.mahalanobis": "mahalanobis",
            "distmeasures.numeric.seuclidean": "seuclidean",
            "distmeasures.angular.correlation_distance": "correlation",
            "distmeasures.binary.hamming": "hamming",
        }[module]
        # Binary validation rejects a bool dtype, so hamming gets 0/1 integers.
        data = ARRAYS["binary"].astype(int) if metric == "hamming" else ARRAYS["numeric"]
        instance = _load_distance_class(metric)()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # small-sample covariance notice
            with pytest.raises(ValueError, match="Unknown computation mode"):
                instance.compute(data, data)
