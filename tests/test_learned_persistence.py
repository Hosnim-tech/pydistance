# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Round-trip tests for the linear learned metrics' saved state.

LMNN, NCA and RCA share one save/load implementation, driven by two
declarations on each class: ``state_fields`` names the learned attributes to
write, ``init_fields`` the constructor arguments needed to rebuild the
instance. That is a good deal less code than three hand-written pairs, and it
moves the risk: a field left out of a declaration produces a file that loads
without complaint and a metric that is quietly missing part of itself.

The per-metric tests in test_learned check L_, M_ and n_features_. These check
everything each metric says it persists, by reading the declaration rather than
a list written out here - so a field added to one and not to the other fails.
"""

import numpy as np
import pytest

from distmeasures.learned._linear_base import LinearMetricBase
from distmeasures.registry import _load_distance_class

LINEAR_METRICS = ["lmnn", "nca", "rca"]

# Written out by hand, on purpose. Everything else in this file reads
# ``state_fields`` and ``init_fields`` off the class, which makes those tests
# blind in one direction: delete a field from a declaration and both the code
# and the check move together, so nothing fails. These literals are the file
# format as a fact independent of the code that writes it - the keys in every
# archive this package has produced, and the attributes a load must restore.
ARCHIVE_KEYS = {
    "lmnn": {"L", "M", "n_features", "classes", "k", "mu", "n_components",
             "n_iter", "loss_history"},
    "nca": {"L", "M", "n_features", "classes", "n_components", "n_iter",
            "loss_history"},
    "rca": {"L", "M", "C", "n_features", "classes", "mean", "n_components",
            "regularization"},
}

RESTORED_ATTRIBUTES = {
    "lmnn": {"L_", "M_", "n_features_", "classes_", "n_iter_", "loss_history_",
             "k", "mu", "n_components"},
    "nca": {"L_", "M_", "n_features_", "classes_", "n_iter_", "loss_history_",
            "n_components"},
    "rca": {"L_", "M_", "C_", "n_features_", "classes_", "mean_",
            "n_components", "regularization"},
}

RNG = np.random.default_rng(90210)
X = RNG.random((30, 4))
LABELS = np.array([0] * 15 + [1] * 15)


def _fitted(name, **kwargs):
    metric = _load_distance_class(name)(**kwargs)
    metric.fit(X, LABELS)
    return metric


def _same(a, b):
    """Compare two persisted values without caring which container they use."""
    if isinstance(a, (list, np.ndarray)) or isinstance(b, (list, np.ndarray)):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


class TestDeclaredStateSurvivesARoundTrip:

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_every_learned_field_comes_back(self, name, tmp_path):
        metric = _fitted(name)
        path = str(tmp_path / f"{name}.npz")
        metric.save(path)
        loaded = type(metric).load(path)

        assert metric.state_fields, f"{name} declares no state to persist"
        for attribute in metric.state_fields:
            before, after = getattr(metric, attribute), getattr(loaded, attribute)
            assert _same(before, after), (
                f"{name}.{attribute} did not survive the round trip: "
                f"{before!r} became {after!r}"
            )

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_every_constructor_argument_comes_back(self, name, tmp_path):
        metric = _fitted(name)
        path = str(tmp_path / f"{name}.npz")
        metric.save(path)
        loaded = type(metric).load(path)

        for attribute in metric.init_fields:
            assert _same(getattr(metric, attribute), getattr(loaded, attribute)), (
                f"{name}.{attribute} was not restored from the archive"
            )

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_the_loaded_metric_measures_identically(self, name, tmp_path):
        metric = _fitted(name)
        path = str(tmp_path / f"{name}.npz")
        metric.save(path)
        loaded = type(metric).load(path)

        np.testing.assert_array_equal(metric.compute(X[:6]), loaded.compute(X[:6]))
        np.testing.assert_array_equal(
            metric.compute(X[0], X[1:5]), loaded.compute(X[0], X[1:5])
        )
        assert metric.compute(X[0], X[1]) == loaded.compute(X[0], X[1])
        np.testing.assert_array_equal(metric.transform(X[:6]), loaded.transform(X[:6]))

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_an_absent_component_count_round_trips(self, name, tmp_path):
        """None is the default and the awkward case.

        NCA and RCA encode it as -1 so the archive holds no object array; LMNN
        writes it straight through, because files already written that way have
        to keep loading. Both encodings have to come back as None.
        """
        metric = _fitted(name)
        assert metric.n_components is None
        path = str(tmp_path / f"{name}.npz")
        metric.save(path)
        assert type(metric).load(path).n_components is None

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_an_explicit_component_count_round_trips(self, name, tmp_path):
        metric = _fitted(name, n_components=2)
        path = str(tmp_path / f"{name}.npz")
        metric.save(path)
        assert type(metric).load(path).n_components == 2


class TestPersistenceMechanics:

    def test_an_unfitted_metric_refuses_to_save(self, tmp_path):
        for name in LINEAR_METRICS:
            metric = _load_distance_class(name)()
            with pytest.raises(RuntimeError, match="not fitted"):
                metric.save(str(tmp_path / f"{name}.npz"))

    def test_the_archive_key_drops_the_trailing_underscore(self):
        """L_ is stored as L, which is the layout of files already written."""
        assert LinearMetricBase._archive_key("L_") == "L"
        assert LinearMetricBase._archive_key("n_features_") == "n_features"
        assert LinearMetricBase._archive_key("loss_history_") == "loss_history"

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_the_archive_holds_exactly_the_documented_keys(self, name, tmp_path):
        """Checked against the literals above, not against the declaration.

        Comparing the file with ``state_fields`` would pass however much was
        dropped, since the same declaration drives both the writing and the
        expectation. These keys are also the file format: R's load_distance()
        reads the same names.
        """
        metric = _fitted(name)
        path = str(tmp_path / f"{name}.npz")
        metric.save(path)

        with np.load(path, allow_pickle=True) as archive:
            written = set(archive.files)

        assert written == ARCHIVE_KEYS[name], (
            f"{name} wrote {sorted(written)}, "
            f"expected {sorted(ARCHIVE_KEYS[name])}"
        )

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_a_loaded_metric_restores_every_documented_attribute(self, name, tmp_path):
        metric = _fitted(name)
        path = str(tmp_path / f"{name}.npz")
        metric.save(path)
        loaded = type(metric).load(path)

        # A sentinel rather than None: n_components is legitimately None here,
        # so None cannot double as "the attribute was never set".
        missing = object()
        for attribute in RESTORED_ATTRIBUTES[name]:
            restored = getattr(loaded, attribute, missing)
            assert restored is not missing, f"{name}.{attribute} is not set at all"
            assert _same(getattr(metric, attribute), restored), (
                f"{name}.{attribute} did not survive the round trip"
            )

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_the_declarations_agree_with_the_documented_format(self, name):
        """Ties the two together, so neither can drift alone."""
        cls = _load_distance_class(name)
        declared = {LinearMetricBase._archive_key(a) for a in cls.state_fields}
        declared |= set(cls.init_fields)
        assert declared == ARCHIVE_KEYS[name]


class TestIterationBudget:
    """A budget below 1 is refused rather than crashing inside fit.

    Both iterative metrics read the loop variable after the loop to record how
    many passes they ran. max_iter=0 skips the loop, leaving that variable
    unbound, and fit() died with an UnboundLocalError naming an internal name.
    Every line of the loop was already covered - by tests that pass a budget
    above zero - so line coverage never showed the gap. A type checker did.
    """

    ITERATIVE = ["lmnn", "nca"]

    @pytest.mark.parametrize("name", ITERATIVE)
    @pytest.mark.parametrize("budget", [0, -1, -100])
    def test_a_budget_below_one_is_refused(self, name, budget):
        metric = _load_distance_class(name)(max_iter=budget)
        with pytest.raises(ValueError, match="at least one iteration"):
            metric.fit(X, LABELS)

    @pytest.mark.parametrize("name", ITERATIVE)
    def test_the_message_names_the_metric_and_the_value(self, name):
        metric = _load_distance_class(name)(max_iter=0)
        with pytest.raises(ValueError) as raised:
            metric.fit(X, LABELS)
        assert metric.display_name in str(raised.value)
        assert "max_iter=0" in str(raised.value)

    @pytest.mark.parametrize("name", ITERATIVE)
    def test_a_single_iteration_still_fits(self, name):
        """The boundary the rejection must not swallow."""
        metric = _load_distance_class(name)(max_iter=1)
        metric.fit(X, LABELS)
        assert metric.n_iter_ == 1
        assert metric.L_ is not None
        assert np.all(np.isfinite(metric.compute(X[:4])))

    @pytest.mark.parametrize("name", ITERATIVE)
    def test_the_check_runs_before_the_data_is_touched(self, name):
        """A bad budget is reported even when the data is also unusable.

        Ordering matters: validate_training_data would otherwise raise first
        and hide the argument that is actually wrong.
        """
        metric = _load_distance_class(name)(max_iter=0)
        with pytest.raises(ValueError, match="at least one iteration"):
            metric.fit(np.zeros((0, 4)), np.array([]))

    def test_rca_has_no_budget_to_validate(self):
        """RCA is closed-form, so the guard does not apply to it."""
        assert not hasattr(_load_distance_class("rca")(), "max_iter")


class TestSharedComputationIsInherited:
    """The three metrics take their computation from the base, not their own."""

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_the_computation_methods_are_not_reimplemented(self, name):
        cls = _load_distance_class(name)
        assert issubclass(cls, LinearMetricBase)
        for method in (
            "compute", "_compute_point_to_point", "_compute_point_to_array",
            "_compute_array_to_array", "_compute_pairwise", "transform",
            "_validate_compute_input", "_check_is_fitted", "save", "load",
        ):
            assert method not in vars(cls), (
                f"{name} overrides {method}; it was collapsed into the base "
                f"because all three had the same one"
            )

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_each_metric_still_supplies_its_own_training(self, name):
        cls = _load_distance_class(name)
        assert "fit" in vars(cls), f"{name} must define its own fit"
        assert "name" in vars(cls)

    @pytest.mark.parametrize("name", LINEAR_METRICS)
    def test_the_axis_rejection_names_the_metric(self, name):
        """display_name reaches the message a caller sees."""
        metric = _fitted(name)
        with pytest.raises(ValueError, match=metric.display_name):
            metric.compute(X[:4], X[:4], axis=1)
