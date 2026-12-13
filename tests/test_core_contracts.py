# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Tests for the four core files: base, io, registry and demo.

These sit under every metric, so a fault here is a fault everywhere: for
example, load_data discarding the first row of a headerless semicolon, tab or
space separated file, or sibling functions disagreeing about what a missing
first argument means.
"""

import warnings

import numpy as np
import pytest

from distmeasures import io as dio
from distmeasures.base import BaseDistance
from distmeasures.registry import (
    DISTANCE_REGISTRY,
    get_available_distances,
    register_distance,
)


class TestTheBaseDoesNotDeclareWhatItCalls:
    """_dispatch calls four methods the base deliberately does not declare.

    Declaring them looked like an improvement - it would name the missing
    method instead of failing with a bare AttributeError, and it would let
    _dispatch be type-checked. It was tried and measured: six errors became
    231, because every metric narrows those signatures. l1_log requires an
    epsilon, Minkowski a p, and a subclass may not narrow a parameter, so no
    single declaration fits them all.

    This test records the consequence, so the next person to have the idea
    finds the reason rather than repeating the experiment.
    """

    METHODS = ["_compute_point_to_point", "_compute_point_to_array",
               "_compute_array_to_array", "_compute_pairwise"]

    @pytest.mark.parametrize("method", METHODS)
    def test_the_base_leaves_them_to_the_subclass(self, method):
        assert not hasattr(BaseDistance, method), (
            f"{method} is declared on BaseDistance; see this class's docstring "
            "for what that costs"
        )

    @pytest.mark.parametrize("method", METHODS)
    def test_a_metric_that_omits_one_fails_when_it_is_reached(self, method):
        class Incomplete(BaseDistance):
            @property
            def name(self):
                return "incomplete"

            def compute(self, x, y=None, axis=0):
                return self._dispatch(x, y, axis)

        with pytest.raises(AttributeError, match=method):
            getattr(Incomplete(), method)

    @pytest.mark.parametrize("name", sorted(DISTANCE_REGISTRY))
    def test_every_metric_that_dispatches_supplies_them(self, name):
        """What the declaration would have enforced, enforced by test instead."""
        from distmeasures.registry import _load_distance_class
        import inspect

        cls = _load_distance_class(name)
        if "_dispatch" not in inspect.getsource(cls):
            return  # the structure metrics route themselves
        defined = {m for m in self.METHODS if any(hasattr(k, m) for k in cls.__mro__)}
        assert defined, f"{name} delegates to _dispatch but defines none of them"


class TestLoadDataKeepsEveryRow:
    """The header heuristic must not consume data.

    load_data tries (delimiter, skiprows) combinations in order and returns the
    first that parses. Semicolon, tab and space were each tried with skiprows=1
    before skiprows=0, so a headerless file of that kind parsed by discarding
    its first row - quietly, and returning an ordinary-looking array.
    """

    @pytest.mark.parametrize("delimiter", [",", ";", "\t", " "])
    @pytest.mark.parametrize("header", [True, False])
    def test_both_rows_survive(self, tmp_path, delimiter, header):
        text = (f"a{delimiter}b{delimiter}c\n" if header else "")
        text += f"1{delimiter}2{delimiter}3\n4{delimiter}5{delimiter}6\n"
        path = tmp_path / "d.csv"
        path.write_text(text, encoding="utf-8")
        np.testing.assert_array_equal(dio.load_data(path), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    def test_a_ragged_file_is_refused(self, tmp_path):
        path = tmp_path / "r.csv"
        path.write_text("1,2,3\n4,5\n", encoding="utf-8")
        with pytest.raises(ValueError, match="Could not parse file"):
            dio.load_data(path)


class TestAMissingFirstArgumentIsRefusedConsistently:
    """Only y may be omitted. The three prepare functions used to disagree.

    prepare_data refused None with a clear message; prepare_categorical_data
    returned (None, None); prepare_distribution_data failed inside a comparison
    with "'<' not supported between instances of 'NoneType' and 'int'".
    """

    @pytest.mark.parametrize(
        "fn", [dio.prepare_data, dio.prepare_categorical_data,
               dio.prepare_categorical_data_with_mappings, dio.prepare_distribution_data],
    )
    def test_none_is_refused_and_says_why(self, fn):
        with pytest.raises(TypeError, match="got None|got <class 'NoneType'>"):
            fn(None)

    @pytest.mark.parametrize(
        "fn,arg",
        [(dio.prepare_data, np.array([[1.0, 2.0]])),
         (dio.prepare_categorical_data, np.array([["a", "b"]], dtype=object)),
         (dio.prepare_distribution_data, [0.5, 0.5])],
    )
    def test_omitting_only_y_is_still_allowed(self, fn, arg):
        """The pairwise form the docstrings demonstrate."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = fn(arg)
        assert result[1] is None


class TestRegistrationRefusesAMisuseClearly:

    def test_the_lazy_form_written_positionally_is_explained(self):
        """Its two documented forms are easy to mix up.

        Passing the module path positionally lands it in distance_class, where
        issubclass reported "arg 1 must be a class" - true, and no help.
        """
        with pytest.raises(TypeError, match="pass module_path= and class_name= by keyword"):
            register_distance("oops", "distmeasures.numeric.euclidean", "EuclideanDistance")

    def test_a_class_that_is_not_a_metric_is_refused(self):
        with pytest.raises(TypeError, match="must inherit from BaseDistance"):
            register_distance("bad", dict)

    def test_neither_form_supplied(self):
        with pytest.raises(ValueError, match="Must provide either"):
            register_distance("empty")

    def test_both_documented_forms_work(self):
        from distmeasures import get_distance
        from distmeasures.numeric.euclidean import EuclideanDistance

        register_distance("core_lazy", module_path="distmeasures.numeric.euclidean",
                          class_name="EuclideanDistance")
        register_distance("core_class", EuclideanDistance)
        expected = get_distance("euclidean", np.array([1.0, 2.0]), np.array([4.0, 6.0]))
        assert get_distance("core_lazy", np.array([1.0, 2.0]), np.array([4.0, 6.0])) == expected
        assert get_distance("core_class", np.array([1.0, 2.0]), np.array([4.0, 6.0])) == expected
        for name in ("core_lazy", "core_class"):
            DISTANCE_REGISTRY.pop(name, None)

    def test_an_unknown_name_lists_what_is_available(self):
        from distmeasures import get_distance
        with pytest.raises(ValueError, match="Unknown distance"):
            get_distance("no_such_metric", np.array([1.0]), np.array([2.0]))

    def test_every_registered_metric_loads_and_names_itself(self):
        """Two report their configuration rather than the bare key, by design."""
        from distmeasures.registry import _load_distance_class

        configured = {"kernel", "local"}
        for name in get_available_distances():
            instance = _load_distance_class(name)()
            if name in configured:
                assert instance.name.startswith(name)
            else:
                assert instance.name == name, f"{name} reports {instance.name!r}"


class TestNoMetricAcceptsAnArgumentItIgnores:
    """A keyword a metric does not have must be an error, not a no-op.

    base.py states this as policy: "passing p= to a metric that has no p should
    be a TypeError, not a silently ignored argument". Nine metrics had opted
    out of it by taking **kwargs they never read - the five learned ones and
    four in the information family.

    The cost is not theoretical. mutual_information takes normalize=; were
    normalise=, the British spelling, accepted, the unnormalised default would
    come back instead: 0.462098 where 0.456888 was asked for. A plausible
    number, silently not the requested one.

    This sweeps every registered metric rather than naming some, because a
    hand-written list is easy to leave one short, and the metric left out is
    the one the check would miss.
    """

    # Inputs are tried in turn until one is accepted, so each metric is
    # exercised with data of a kind it understands.
    CANDIDATES = [
        (np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.25, 0.25, 0.25, 0.25])),
        (np.array([1, 0, 1, 1]), np.array([1, 1, 0, 1])),
        (np.array([1, 2, 3, 1]), np.array([1, 2, 4, 2])),
        ("kitten", "sitting"),
    ]

    def _usable_input(self, name):
        from distmeasures import get_distance
        for a, b in self.CANDIDATES:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    get_distance(name, a, b)
                return a, b
            except Exception:
                continue
        return None

    @pytest.mark.parametrize("name", sorted(DISTANCE_REGISTRY))
    def test_an_unknown_keyword_is_refused(self, name):
        from distmeasures import get_distance
        usable = self._usable_input(name)
        if usable is None:
            pytest.skip(f"{name} needs fitting or a structured input to compute")
        a, b = usable
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(TypeError):
                get_distance(name, a, b, definitely_not_a_real_parameter=99)
