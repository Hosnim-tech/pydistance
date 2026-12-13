# SPDX-FileCopyrightText: 2026 The distmeasures authors
# SPDX-License-Identifier: MIT

"""Every metric must agree with itself across both pairwise strategies.

`get_optimal_memory_strategy` picks between a broadcasting path and a chunked
path purely on estimated memory, i.e. on dataset size. That is meant to be an
optimisation, invisible in the output. When the two paths drift apart, the same
data returns different numbers depending only on how many rows were passed in,
which is how the Lin diagonal bug went unnoticed, and how the Roger-Tanimoto
chunked path stayed broken (it raised on any input large enough to select it).

This module forces each strategy in turn and compares the full matrices.
"""

import importlib
import warnings

import numpy as np
import pytest

from distmeasures.registry import DISTANCE_REGISTRY, _load_distance_class


_rng = np.random.default_rng(2)
NUMERIC = _rng.random((14, 5)) + 0.5
BINARY = _rng.integers(0, 2, (14, 9))
CATEGORICAL = _rng.integers(0, 4, (14, 5))
DISTRIBUTION = _rng.random((14, 6))
DISTRIBUTION /= DISTRIBUTION.sum(axis=1, keepdims=True)

_BINARY_METRICS = {
    "jaccard", "dice", "simple_matching", "russell_rao", "yule_q", "yule_w",
    "hamann", "ochiai_i", "ochiai_ii", "baroni_urbani_i", "baroni_urbani_ii",
    "sokal_sneath_i", "sokal_sneath_ii", "sokal_sneath_iii", "mountford",
    "cole", "roger_tanimoto", "goodman_kruskal", "hamming",
}
_CATEGORICAL_METRICS = {
    "match_mismatch", "overlap_coefficient", "gower_categorical", "eskin", "iof", "of",
    "goodall", "gambaryan", "lin", "lin_normalized", "smirnov",
}
_DISTRIBUTION_METRICS = {
    "kullback_leibler", "jensen_shannon", "hellinger", "bhattacharyya",
    "jeffrey", "total_variation", "vicis_wave_hedges",
    "vicis_symmetric_chi_square",
}

# Metrics this check cannot drive generically:
#   learned metrics need fit() first; tree/graph need tree/graph inputs;
#   ncd and the information metrics take sequences or label vectors;
#   seuclidean needs an explicit V in pairwise mode.
_UNDRIVABLE = {
    "lmnn", "rca", "nca", "kernel", "local", "tree_edit", "graph_edit", "ncd",
    "mutual_information", "variation_of_information", "joint_entropy",
    "seuclidean",
}

# No known divergences. Record any metric here (name -> reason) to downgrade it
# to xfail rather than deleting its case, so the gap stays visible in every run.
_KNOWN_DIVERGENT = {}


def _sample_for(name):
    if name in _BINARY_METRICS:
        return BINARY
    if name in _CATEGORICAL_METRICS:
        return CATEGORICAL
    if name in _DISTRIBUTION_METRICS:
        return DISTRIBUTION
    return NUMERIC


def _strategy_module(name):
    """
    Module whose get_optimal_memory_strategy governs this metric's pairwise path.

    That is not always the metric's own module: where a family shares a base
    class (the Yule and Baroni-Urbani pairs), _compute_pairwise is inherited and
    the symbol to patch lives in the base module. Resolving via the defining
    class keeps the sweep honest when metrics are refactored onto a base.
    """
    cls = _load_distance_class(name)
    pairwise = getattr(cls, "_compute_pairwise", None)
    if pairwise is not None:
        module = importlib.import_module(pairwise.__module__)
        if hasattr(module, "get_optimal_memory_strategy"):
            return module
    module = importlib.import_module(DISTANCE_REGISTRY[name][0])
    return module if hasattr(module, "get_optimal_memory_strategy") else None


def _metrics_with_two_paths():
    """Registered metrics whose pairwise path dispatches on a memory strategy."""
    names = []
    for name in sorted(DISTANCE_REGISTRY):
        if name in _UNDRIVABLE:
            continue
        if _strategy_module(name) is not None:
            names.append(name)
    return names


def _compute_under_strategy(name, forced, data):
    """Run a metric's pairwise computation with one strategy forced."""
    module = _strategy_module(name)
    original = module.get_optimal_memory_strategy
    try:
        module.get_optimal_memory_strategy = lambda *a, **k: (forced, {})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(_load_distance_class(name)().compute(data), dtype=float)
    finally:
        module.get_optimal_memory_strategy = original


PAIRWISE_METRICS = _metrics_with_two_paths()


def test_sweep_covers_the_registry():
    """Guard the guard: this must actually be exercising most of the library."""
    # Ten metrics have a single pairwise path and are checked against
    # point-to-point calls in test_mode_agreement.py instead: the classic
    # numeric distances (scipy's pdist), the angular measures (one matrix
    # product) and Mahalanobis (its own chooser).
    assert len(PAIRWISE_METRICS) >= 40, (
        f"only {len(PAIRWISE_METRICS)} metrics discovered; the strategy-dispatch "
        "pattern may have changed and this sweep may no longer be checking anything"
    )


# Metrics that inherit _compute_pairwise from a shared base rather than defining
# it themselves. Named explicitly because a loose count threshold will not notice
# a handful of them dropping out of discovery.
INHERITED_PAIRWISE = ["yule_q", "yule_w", "baroni_urbani_i", "baroni_urbani_ii"]


@pytest.mark.parametrize("name", INHERITED_PAIRWISE)
def test_base_class_metrics_are_discovered(name):
    """Metrics sharing a base must still be reachable by the strategy sweep."""
    assert name in PAIRWISE_METRICS, (
        f"{name} inherits its pairwise path from a base class and dropped out of "
        "the sweep; _strategy_module must resolve the module that defines it"
    )


@pytest.mark.parametrize("name", PAIRWISE_METRICS)
def test_both_pairwise_paths_agree(name):
    """Broadcasting and chunked must produce identical pairwise matrices."""
    if name in _KNOWN_DIVERGENT:
        pytest.xfail(_KNOWN_DIVERGENT[name])

    data = _sample_for(name)
    broadcasting = _compute_under_strategy(name, "broadcasting", data)
    chunked = _compute_under_strategy(name, "chunked", data)

    assert broadcasting.shape == chunked.shape, (
        f"{name}: shape differs between paths, "
        f"{broadcasting.shape} vs {chunked.shape}"
    )
    assert np.allclose(broadcasting, chunked, equal_nan=True, atol=1e-9), (
        f"{name}: pairwise result depends on which memory strategy ran"
    )


@pytest.mark.parametrize("name", PAIRWISE_METRICS)
def test_chunked_path_does_not_raise(name):
    """The chunked path is only reached on large inputs, so nothing else covers it.

    Roger-Tanimoto's chunked helper double-promoted its point argument to 3-D and
    raised on every call; no test caught it because every fixture was small
    enough to take the broadcasting path.
    """
    _compute_under_strategy(name, "chunked", _sample_for(name))
